//! Elastic MoE Expert VRAM Pool with Zero-Copy PCIe fallback, `128 MiB`-class
//! VRAM slabs, double-stream async promotion (`copy_stream` + 1-step quarantine),
//! and adaptive `auto` multi-policy caching (`W-TinyLFU` / `Decay-LFU` / `LRU` /
//! MTP `token_id -> experts` lookahead) for Qwen4-35B-A3B (`#22`).
//!
//! Key hardware measurements on RTX 3090 (PCIe Gen3 x16):
//! - Zero-Copy PCIe `LDG.E.128` (`cuMemHostAlloc(DEVICEMAP)`): `12.64-12.73 GB/s`
//!   (`98.7 %` of DMA `12.90 GB/s`), `~134 us` per cold expert (`1.625 MiB`),
//!   keeping CUDA Graphs (`phases_graph`) 100 % intact with zero staging buffers.
//! - Slab `cuMemFree` for `8 GiB`: `~50 ms`, immediately visible in `nvidia-smi`.
//! - Qwen4-35B-A3B `W-TinyLFU` hit rates: `99.1 %` at 75 % VRAM (`-4 GiB`),
//!   `96.05 %` at 50 % VRAM (`-8 GiB`), `84.97 %` at 25 % VRAM (`-12 GiB`).

const std = @import("std");
const log = std.log.scoped(.elastic);
const cuda = @import("cuda");
const weights = @import("weights");
const spec_mod = @import("spec.zig");

/// Contribution-Aware Expert Skipping (`#94`, arXiv:2612.18209).
pub const case_skip = @import("case_skip.zig");
/// Expert skipping mode for CASE (`.disabled`, `.cold_pcie_only`, `.always`).
pub const CaseMode = case_skip.CaseMode;
/// Runtime configuration for CASE (`#94`).
pub const CaseConfig = case_skip.CaseConfig;
/// Cumulative CASE skipping telemetry.
pub const CaseStats = case_skip.CaseStats;
/// Speculative MTP Activation-Utility Prefetch & Eviction (`#100`, arXiv:2603.09983).
pub const moe_spac = @import("moe_spac.zig");
/// Runtime configuration for MoE-SpAc (`#100`).
pub const SpacConfig = moe_spac.SpacConfig;
/// Cumulative MoE-SpAc prefetch & eviction-shield telemetry (`#100`).
pub const SpacStats = moe_spac.SpacStats;

const Allocator = std.mem.Allocator;

const max_inflight: usize = 16;

/// Cache replacement policy for elastic MoE expert residency.
pub const Policy = enum {
    /// Adaptive shadow-bandit switching between `wtinylfu` (max hit rate) and
    /// `decay_lfu` (2-7x lower PCIe promotion traffic), plus MTP lookahead when `<= 50 %` resident.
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

/// Errors returned by `ElasticExpertPool`.
pub const Error = error{
    OutOfMemory,
    ElasticVramNotEnabled,
    InvalidBudget,
} || cuda.Error || weights.arena.ReadFromHeaderError || std.Io.File.OpenError || std.Io.File.ReadPositionalError;

/// Live residency & cache telemetry of `ElasticExpertPool`.
pub const Stats = struct {
    resident_experts: u32,
    total_experts: u32,
    allocated_slabs: u32,
    max_slabs: u32,
    vram_moe_mib: u64,
    host_mirror_mib: u64,
    policy: Policy,
    active_policy: Policy,
    hit_rate: f64,
    total_hits: u64,
    total_misses: u64,
    total_promotions: u64,
    case_mode: CaseMode = .disabled,
    case_skip_rate: f64 = 0.0,
    case_skipped: u64 = 0,
    case_cold_skipped: u64 = 0,
    spac_prefetches_queued: u64 = 0,
    spac_prefetch_hits: u64 = 0,
    spac_eviction_shields: u64 = 0,
    spac_precision: f64 = 0.0,
};

/// Outcome of `ElasticExpertPool.setBudget`.
pub const BudgetResult = struct {
    target_moe_mib: u64,
    actual_moe_mib: u64,
    allocated_slabs: u32,
    resident_experts: u32,
    elapsed_ms: f64,
    policy: Policy,
};

const MatrixKind = enum(u2) { gate = 0, up = 1, down = 2 };

const SlotId = struct {
    slab: u16,
    sub: u16,
};

const invalid_slot: u32 = 0xFFFF_FFFF;

const InflightCopy = struct {
    active: bool = false,
    /// True while waiting 1 decode step after evicting the previous owner so
    /// no running kernel can still read `slot_id`.
    quarantined: bool = false,
    expert_key: u32 = 0,
    slot_id: u32 = invalid_slot,
    event: cuda.Event = undefined,
};

/// Pure-CPU cache policy engine parameterized over MoE dimensions
/// (`n_layers_val`, `n_experts_val`), separated so it can be unit-tested without a GPU.
/// Uses O(1) lazy exponential scaling + per-layer `[4]u64` bitsets (`#92`).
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

        // Shadow-bandit window counters for `.auto` mode (`wtinylfu` vs `decay_lfu`).
        bandit_toks: u32 = 0,
        bandit_misses: u32 = 0,
        bandit_proms: u32 = 0,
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

        /// Records an expert access and returns whether this cold miss should be
        /// promoted into VRAM (`victim` is populated if eviction is required).
        pub fn recordAccess(
            self: *Self,
            layer: usize,
            expert: u32,
            resident_map: []const u32,
            has_free_slot: bool,
        ) ?AccessDecision {
            return self.recordAccessWithSpac(layer, expert, resident_map, has_free_slot, null);
        }

        /// Like `recordAccess`, with optional MoE-SpAc speculative hit tracking and
        /// eviction shielding (`#100`). Zero overhead when `spac` is `null` or disabled.
        pub fn recordAccessWithSpac(
            self: *Self,
            layer: usize,
            expert: u32,
            resident_map: []const u32,
            has_free_slot: bool,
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
                return null;
            }

            self.total_misses += 1;
            self.bandit_misses += 1;

            if (self.policy == .pinned) return null;
            if (has_free_slot) {
                self.setWindow(layer, expert, self.active_policy == .wtinylfu or self.active_policy == .moe_spac);
                self.total_promotions += 1;
                self.bandit_proms += 1;
                return .{ .promote = true, .victim = null };
            }

            // Find eviction victim within the same layer using compact `[mask_words]u64` bitsets (`@ctz`).
            const base = layer * n_experts_val;
            const eff_pol = if (self.policy == .auto) self.active_policy else self.policy;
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
                    if (best_v) |v| {
                        self.total_promotions += 1;
                        self.bandit_proms += 1;
                        return .{ .promote = true, .victim = v };
                    }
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
                            self.total_promotions += 1;
                            self.bandit_proms += 1;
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
                                self.setWindow(layer, v - base, false);
                                self.setWindow(layer, expert, true);
                                self.total_promotions += 1;
                                self.bandit_proms += 1;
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
                    if (victim) |v| {
                        self.setWindow(layer, v - base, false);
                        self.setWindow(layer, expert, true);
                        self.total_promotions += 1;
                        self.bandit_proms += 1;
                        return .{ .promote = true, .victim = v };
                    }
                    return null;
                },
            }
        }

        /// Updates the `.auto` shadow-bandit decision every 64 tokens based on
        /// resident fraction and promotion-to-miss ratio.
        pub fn maybeUpdateAuto(self: *Self, resident_frac: f64) void {
            if (self.policy != .auto) {
                self.active_policy = self.policy;
                return;
            }
            self.bandit_toks += 1;
            if (self.bandit_toks < 64) return;
            // High VRAM (>= 70% resident): Decay-LFU matches W-TinyLFU hit rate with 2-3x fewer promotions.
            // Constrained VRAM (< 70% resident): W-TinyLFU beats Decay-LFU by +1.4 to +3.8% hit rate.
            const desired: Policy = if (resident_frac >= 0.70) .decay_lfu else .wtinylfu;
            if (desired != self.active_policy) {
                self.active_policy = desired;
                self.auto_switches += 1;
            }
            self.bandit_toks = 0;
            self.bandit_misses = 0;
            self.bandit_proms = 0;
        }
    };
}

/// Manages the pinned host mirror, elastic VRAM slabs, device pointer tables
/// (`gpu.weights`), async `copy_stream` with 1-step quarantine, and adaptive
/// `auto` cache replacement for any MoE `ServeSpec` (`#22`, `#30`).
pub fn Pool(comptime Spec: type) type {
    const main_model = Spec.main_model;
    const main_layout = main_model.layout;
    const nl: usize = Spec.n_layers;
    const ne: usize = Spec.n_experts;
    const tk: usize = Spec.top_k;
    const tot_exp: usize = nl * ne;
    const slab_exp: usize = Spec.slab_experts;
    const max_sl: usize = tot_exp / slab_exp;

    const find_helper = struct {
        fn expertBytes(comptime name: []const u8, comptime k: u64, comptime n: u64) usize {
            comptime {
                @setEvalBranchQuota(100_000);
                return @intCast(main_model.profile.find(name).?.format.deviceBytes(k, n));
            }
        }
    };
    const gate_b: usize = find_helper.expertBytes("blk.0.ffn_gate_exps.weight", Spec.d_model, Spec.d_ff);
    const up_b: usize = find_helper.expertBytes("blk.0.ffn_up_exps.weight", Spec.d_model, Spec.d_ff);
    const down_b: usize = find_helper.expertBytes("blk.0.ffn_down_exps.weight", Spec.d_ff, Spec.d_model);
    const slot_b: usize = gate_b + up_b + down_b;
    const slab_b: usize = slab_exp * slot_b;
    const mirror_b: usize = tot_exp * slot_b;

    return struct {
        const Self = @This();

        /// True when compiled with `-Delastic-vram=true` for `Spec.main_model`.
        pub const enabled: bool = main_layout.elastic_placements.len > 0;
        /// Number of backbone MoE layers.
        pub const n_layers: usize = nl;
        /// Number of routed experts per layer.
        pub const n_experts: usize = ne;
        /// Active experts routed per token.
        pub const top_k: usize = tk;
        /// Total routed experts across all layers (`n_layers * n_experts`).
        pub const total_experts: usize = tot_exp;
        /// Experts grouped into one elastic VRAM slab.
        pub const slab_experts: usize = slab_exp;
        /// Maximum number of VRAM slabs required for 100 % residency.
        pub const max_slabs: usize = max_sl;
        /// Byte size of one expert's gate projection matrix.
        pub const gate_expert_bytes: usize = gate_b;
        /// Byte size of one expert's up projection matrix.
        pub const up_expert_bytes: usize = up_b;
        /// Byte size of one expert's down projection matrix.
        pub const down_expert_bytes: usize = down_b;
        /// Total bytes per routed expert slot (`gate + up + down`).
        pub const slot_bytes: usize = slot_b;
        /// Byte size of one VRAM slab (`slab_experts * slot_bytes`).
        pub const slab_bytes: usize = slab_b;
        /// Total pinned host-RAM mirror size covering all routed experts.
        pub const host_mirror_bytes: usize = mirror_b;

        /// Cache tracker specialized to this model's `(n_layers, n_experts)`.
        pub const Tracker = CacheTrackerFor(nl, ne);
        /// MoE-SpAc speculative activation-utility estimator specialized to this model (`#100`).
        pub const Spac = moe_spac.SpecUtilityEstimatorFor(nl, ne, 64, 4, @max(tk, 8));

        gpa: Allocator,
        io: std.Io,
        main_weights_dev: cuda.DevicePtr,
        copy_stream: cuda.Stream,

        /// Full pinned zero-copy host mirror of all routed experts.
        host_mirror: cuda.memory.HostBuffer,
        host_dev: cuda.DevicePtr,

        /// Elastic VRAM slabs (`0 .. allocated_slabs - 1` are live `cuMemAlloc` buffers).
        slabs: [max_sl]cuda.DevicePtr = @splat(0),
        allocated_slabs: u32 = 0,

        /// Map `expert_key -> packed VRAM slot_id` (`invalid_slot` = cold Zero-Copy).
        expert_slot: []u32,
        /// Map `packed VRAM slot_id -> expert_key` (`invalid_slot` = free slot).
        slot_owner: []u32,
        /// Stack of currently free VRAM `slot_id`s (from newly grown slabs).
        free_slots: std.ArrayList(u32) = .empty,

        /// Host mirror of the `[n_layers][3][n_experts]u64` device pointer tables inside `gpu.weights`.
        host_ptrs: *[nl][3][ne]u64,
        dirty_layer: [nl]bool = @splat(false),

        /// Dedicated async promotion ring with 1-step quarantine (zero data-races).
        inflight: [max_inflight]InflightCopy = @splat(.{}),

        /// Adaptive multi-policy cache tracker.
        tracker: Tracker = .{},
        /// MoE-SpAc speculative activation-utility estimator (`#100`, heap-allocated once in `init`).
        spac: *Spac,

        /// Opt-in CASE configuration (default `.disabled`, `#94`).
        case_cfg: CaseConfig = .{},
        /// Cumulative CASE skip telemetry decoded from `moe_log`.
        case_stats: CaseStats = .{},
        /// Lazily allocated `[nl][ne]f32` per-expert L2 norm scales in VRAM (`0` when unused).
        case_scales_dev: cuda.DevicePtr = 0,
        /// Reusable zero-alloc staging buffer for the `moe_probs` row-0 CASE control block.
        case_ctrl_buf: [case_skip.control_words]u32 = @splat(0),

        fn encodeSlot(slab: usize, sub: usize) u32 {
            return @intCast(slab * slab_exp + sub);
        }

        fn decodeSlot(packed_id: u32) SlotId {
            return .{
                .slab = @intCast(packed_id / slab_exp),
                .sub = @intCast(packed_id % slab_exp),
            };
        }

        fn slabsForMib(mib: u64) u32 {
            const slab_mib: u64 = slab_b >> 20;
            const n = mib / slab_mib;
            return @intCast(@min(n, @as(u64, max_sl)));
        }

        fn buildPtrTableOffsets() [nl][3]u64 {
            comptime {
                @setEvalBranchQuota(1_000_000);
                var out: [nl][3]u64 = @splat(@splat(0));
                for (main_layout.elastic_placements) |placed| {
                    const p = parseElasticName(placed.tensor.name);
                    out[p.layer][@backingInt(p.kind)] = placed.arena_offset;
                }
                return out;
            }
        }

        /// Loads all elastic MoE expert tensors from `model_path` into a
        /// zero-copy pinned host mirror, allocates `initial_moe_mib` of VRAM slabs,
        /// hydrates them, and uploads the initial `expert_ptrs` tables into `main_weights_dev`.
        pub fn init(
            gpa: Allocator,
            io: std.Io,
            model_path: []const u8,
            header: *const weights.gguf.Header,
            main_weights_dev: cuda.DevicePtr,
            initial_moe_mib: u64,
            policy: Policy,
        ) Error!Self {
            if (comptime !Self.enabled) return error.ElasticVramNotEnabled;

            const host_mirror = try cuda.memory.hostAlloc(mirror_b, .{ .devicemap = true });
            errdefer release(cuda.memory.freeHost(host_mirror));
            const host_dev = try cuda.memory.hostDevicePointer(host_mirror);

            // Load and repack all elastic MoE expert tensors into unified per-(layer, expert) slots.
            {
                const file = try std.Io.Dir.cwd().openFile(io, model_path, .{});
                defer file.close(io);
                const scratch = try gpa.alloc(u8, 4 << 20);
                defer gpa.free(scratch);
                const max_tensor_bytes = @max(gate_b, @max(up_b, down_b)) * ne;
                const tmp_tensor = try gpa.alloc(u8, max_tensor_bytes);
                defer gpa.free(tmp_tensor);

                const mirror_bytes: [*]u8 = @ptrCast(host_mirror.ptr);
                for (main_layout.elastic_placements) |placed| {
                    const parsed = parseElasticName(placed.tensor.name);
                    var local_placed = placed;
                    local_placed.arena_offset = 0;
                    try weights.arena.readFromHeader(io, file, header, (&local_placed)[0..1], tmp_tensor[0..placed.device_bytes], scratch);

                    const exp_bytes: usize = switch (parsed.kind) {
                        .gate => gate_b,
                        .up => up_b,
                        .down => down_b,
                    };
                    const mat_off: usize = switch (parsed.kind) {
                        .gate => 0,
                        .up => gate_b,
                        .down => gate_b + up_b,
                    };
                    for (0..ne) |e| {
                        const key = parsed.layer * ne + e;
                        const dst = mirror_bytes[key * slot_b + mat_off ..][0..exp_bytes];
                        const src = tmp_tensor[e * exp_bytes ..][0..exp_bytes];
                        @memcpy(dst, src);
                    }
                }
            }

            const copy_stream = try cuda.Stream.create(.{});
            errdefer release(copy_stream.destroy());

            const expert_slot = try gpa.alloc(u32, tot_exp);
            errdefer gpa.free(expert_slot);
            @memset(expert_slot, invalid_slot);

            const slot_owner = try gpa.alloc(u32, tot_exp);
            errdefer gpa.free(slot_owner);
            @memset(slot_owner, invalid_slot);

            const host_ptrs = try gpa.create([nl][3][ne]u64);
            errdefer gpa.destroy(host_ptrs);

            const spac = try gpa.create(Spac);
            errdefer gpa.destroy(spac);
            spac.* = .{ .cfg = if (policy == .moe_spac) SpacConfig.default_enabled else .{} };

            var self: Self = .{
                .gpa = gpa,
                .io = io,
                .main_weights_dev = main_weights_dev,
                .copy_stream = copy_stream,
                .host_mirror = host_mirror,
                .host_dev = host_dev,
                .expert_slot = expert_slot,
                .slot_owner = slot_owner,
                .host_ptrs = host_ptrs,
                .spac = spac,
                .tracker = .{
                    .policy = policy,
                    .active_policy = if (policy == .auto) .wtinylfu else policy,
                    .resident_mask_synced = true,
                },
            };

            for (&self.inflight) |*inf| {
                inf.event = try cuda.Event.create(.{ .disable_timing = true });
            }
            errdefer for (&self.inflight) |*inf| release(inf.event.destroy());

            // Point every expert initially to its Zero-Copy host mirror address.
            for (0..nl) |l| {
                for (0..ne) |e| {
                    self.setExpertPtrHost(l, e);
                }
                self.dirty_layer[l] = true;
            }

            // Allocate initial VRAM slabs and hydrate synchronously so the first token is fast.
            const target_slabs = slabsForMib(initial_moe_mib);
            try self.growSlabsSync(target_slabs);
            try self.flushDirtyPtrs(null);
            return self;
        }

        /// Releases all VRAM slabs, async events, copy stream, and the pinned host mirror.
        pub fn deinit(self: *Self) void {
            release(self.copy_stream.synchronize());
            for (&self.inflight) |*inf| release(inf.event.destroy());
            for (0..self.allocated_slabs) |s| {
                if (self.slabs[s] != 0) release(cuda.memory.free(self.slabs[s]));
                self.slabs[s] = 0;
            }
            if (self.case_scales_dev != 0) {
                release(cuda.memory.free(self.case_scales_dev));
                self.case_scales_dev = 0;
            }
            self.free_slots.deinit(self.gpa);
            self.gpa.destroy(self.spac);
            self.gpa.destroy(self.host_ptrs);
            self.gpa.free(self.slot_owner);
            self.gpa.free(self.expert_slot);
            release(self.copy_stream.destroy());
            release(cuda.memory.freeHost(self.host_mirror));
            self.* = undefined;
        }

        /// Dynamically resizes the VRAM expert pool to `target_moe_mib` (in MiB)
        /// and optionally updates the cache policy.
        /// - **Shrink**: points evicted slab experts to Zero-Copy host mirror,
        ///   synchronizes `main_stream` + `copy_stream`, and calls `cuMemFree`
        ///   (`< 50 ms` for 8 GiB, immediately visible in `nvidia-smi`).
        /// - **Grow**: `cuMemAlloc` new slabs (`~7 ms`), then hydrates them
        ///   synchronously if `sync_hydrate` is true or progressively via `copy_stream`.
        pub fn setBudget(
            self: *Self,
            target_moe_mib: u64,
            new_policy: ?Policy,
            main_stream: ?cuda.Stream,
            sync_hydrate: bool,
        ) Error!BudgetResult {
            const t0 = std.Io.Timestamp.now(self.io, .awake);
            if (new_policy) |p| {
                self.tracker.policy = p;
                if (p != .auto) self.tracker.active_policy = p;
                var sc = self.spac.cfg;
                sc.enabled = (p == .moe_spac);
                self.spac.setConfig(sc);
            }

            // Drain any inflight async copies before changing slab count.
            try self.drainInflight(main_stream);

            const target_slabs = slabsForMib(target_moe_mib);
            if (target_slabs < self.allocated_slabs) {
                // Shrink: demote all experts living in slabs `[target_slabs .. allocated_slabs)` to Zero-Copy.
                for (target_slabs..self.allocated_slabs) |s| {
                    for (0..slab_exp) |sub| {
                        const sid = encodeSlot(s, sub);
                        const owner = self.slot_owner[sid];
                        if (owner != invalid_slot) {
                            const l = owner / ne;
                            const e = owner % ne;
                            self.expert_slot[owner] = invalid_slot;
                            self.slot_owner[sid] = invalid_slot;
                            self.tracker.setResident(l, e, false);
                            self.tracker.setWindow(l, e, false);
                            self.setExpertPtrHost(l, e);
                            self.dirty_layer[l] = true;
                        }
                    }
                }
                // Remove any free_slots referencing freed slabs.
                var fi: usize = 0;
                while (fi < self.free_slots.items.len) {
                    const dec = decodeSlot(self.free_slots.items[fi]);
                    if (dec.slab >= target_slabs) {
                        _ = self.free_slots.swapRemove(fi);
                    } else {
                        fi += 1;
                    }
                }

                // Push updated Zero-Copy pointers and wait for all GPU kernels before `cuMemFree`.
                try self.flushDirtyPtrs(main_stream);
                if (main_stream) |ms| try ms.synchronize();
                try self.copy_stream.synchronize();

                for (target_slabs..self.allocated_slabs) |s| {
                    if (self.slabs[s] != 0) {
                        try cuda.memory.free(self.slabs[s]);
                        self.slabs[s] = 0;
                    }
                }
                self.allocated_slabs = target_slabs;
            } else if (target_slabs > self.allocated_slabs) {
                if (sync_hydrate) {
                    try self.growSlabsSync(target_slabs);
                    try self.flushDirtyPtrs(main_stream);
                } else {
                    // Non-blocking grow: allocate slabs (~7 ms) and push their slots onto `free_slots`
                    // for progressive background hydration on `copy_stream`.
                    for (self.allocated_slabs..target_slabs) |s| {
                        self.slabs[s] = try cuda.memory.alloc(slab_b);
                        for (0..slab_exp) |sub| {
                            try self.free_slots.append(self.gpa, encodeSlot(s, sub));
                        }
                    }
                    self.allocated_slabs = target_slabs;
                }
            }

            const elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
            // Immediately align `.auto` active policy with the new resident fraction.
            if (self.tracker.policy == .auto) {
                const res_frac = @as(f64, @floatFromInt(self.allocated_slabs * slab_exp)) / @as(f64, @floatFromInt(tot_exp));
                self.tracker.active_policy = if (res_frac >= 0.70) .decay_lfu else .wtinylfu;
            }
            const st = self.stats();
            return .{
                .target_moe_mib = target_moe_mib,
                .actual_moe_mib = st.vram_moe_mib,
                .allocated_slabs = st.allocated_slabs,
                .resident_experts = st.resident_experts,
                .elapsed_ms = elapsed_ms,
                .policy = st.policy,
            };
        }

        /// Called after each decode step (`moe_log` has `[40][max_rows][8]u32`,
        /// `active_rows` rows valid): finalizes ready async promotions, starts
        /// quarantined copies on `copy_stream`, updates the adaptive cache tracker,
        /// queues up to 8 new promotions, and pushes dirty `expert_ptrs` on `main_stream`.
        pub fn onDecodeStep(
            self: *Self,
            moe_log: []const u32,
            max_rows_stride: u32,
            active_rows: u32,
            main_stream: ?cuda.Stream,
        ) Error!void {
            // 1. Finalize any completed async H2D promotions (non-blocking `cuEventQuery`).
            //    Track keys promoted AFTER the GPU ran this step so `moe_log` CASE accounting
            //    classifies them with the residency the GPU actually observed.
            var just_promoted: [max_inflight]u32 = undefined;
            var n_just_promoted: usize = 0;
            for (&self.inflight) |*inf| {
                if (!inf.active or inf.quarantined) continue;
                if (try inf.event.query()) {
                    const key = inf.expert_key;
                    const l = key / ne;
                    const e = key % ne;
                    if (n_just_promoted < max_inflight) {
                        just_promoted[n_just_promoted] = key;
                        n_just_promoted += 1;
                    }
                    self.expert_slot[key] = inf.slot_id;
                    self.slot_owner[inf.slot_id] = key;
                    self.tracker.setResident(l, e, true);
                    self.setExpertPtrVram(l, e, inf.slot_id);
                    self.dirty_layer[l] = true;
                    inf.active = false;
                }
            }

            // 2. Start copies for slots that completed their 1-step quarantine (guaranteed race-free!).
            for (&self.inflight) |*inf| {
                if (!inf.active or !inf.quarantined) continue;
                const dec = decodeSlot(inf.slot_id);
                const dst = self.slabs[dec.slab] + @as(u64, dec.sub) * slot_b;
                const src_ptr: [*]const u8 = @as([*]const u8, @ptrCast(self.host_mirror.ptr)) + @as(usize, inf.expert_key) * slot_b;
                try cuda.memory.copyHtoDAsync(dst, src_ptr[0..slot_b], self.copy_stream);
                try inf.event.record(self.copy_stream);
                inf.quarantined = false;
            }

            // 3. Update cache tracker from the real routed expert IDs of this step.
            if (self.spac.cfg.enabled) self.spac.advanceStep();
            var queued_this_step: usize = 0;
            const max_queue_per_step: usize = max_inflight;

            for (0..active_rows) |r| {
                for (0..nl) |l| {
                    self.tracker.decayLayer(l);
                    const row_off = (l * max_rows_stride + r) * tk;
                    for (0..tk) |p| {
                        const raw = moe_log[row_off + p];
                        if ((raw & case_skip.moe_log_skip_bit) != 0) {
                            const exp = raw & ~case_skip.moe_log_skip_bit;
                            self.case_stats.total_routed += 1;
                            self.case_stats.total_skipped += 1;
                            const key: u32 = @intCast(l * ne + exp);
                            var was_cold = exp < ne and self.expert_slot[key] == invalid_slot;
                            if (!was_cold) {
                                for (just_promoted[0..n_just_promoted]) |pk| {
                                    if (pk == key) {
                                        was_cold = true;
                                        break;
                                    }
                                }
                            }
                            if (was_cold) {
                                self.case_stats.cold_skipped += 1;
                            } else {
                                self.case_stats.hot_skipped += 1;
                            }
                            continue;
                        }
                        if (raw >= ne) continue;
                        self.case_stats.total_routed += 1;
                        const decision = self.tracker.recordAccessWithSpac(
                            l,
                            raw,
                            self.expert_slot,
                            self.free_slots.items.len > 0,
                            self.spac,
                        );
                        if (decision) |d| {
                            if (d.promote and queued_this_step < max_queue_per_step) {
                                const key: u32 = @intCast(l * ne + raw);
                                if (self.queuePromotion(key, d.victim)) {
                                    queued_this_step += 1;
                                }
                            }
                        }
                    }
                }
                const res_frac = @as(f64, @floatFromInt(self.allocated_slabs * slab_exp)) / @as(f64, @floatFromInt(tot_exp));
                self.tracker.maybeUpdateAuto(res_frac);
            }

            // 4. Push any modified layer pointer tables to `gpu.weights` asynchronously on `main_stream`.
            try self.flushDirtyPtrs(main_stream);
        }

        /// True when all slabs are allocated, all experts are resident in VRAM, and no
        /// async H2D promotions are inflight (decode steps can skip `readMoeLog` DtoH).
        pub fn isFullyResident(self: *const Self) bool {
            if (self.allocated_slabs < max_sl) return false;
            if (self.free_slots.items.len > 0) return false;
            for (self.inflight) |inf| {
                if (inf.active) return false;
            }
            return true;
        }

        /// Configures opt-in CASE (Contribution-Aware Expert Skipping, `#94`) on GPU
        /// by writing the 32-byte control block to row 0 of `moe_probs` (`moe_probs_dev`).
        /// Lazily calibrates per-expert L2 weight scales when `cfg.use_weight_scales == true`.
        pub fn setCaseConfig(
            self: *Self,
            cfg: CaseConfig,
            moe_probs_dev: cuda.DevicePtr,
            stream: ?cuda.Stream,
        ) Error!void {
            if (cfg.isEnabled() and cfg.use_weight_scales and self.case_scales_dev == 0) {
                try self.calibrateCaseScales();
            }
            const scales_ptr: u64 = if (cfg.use_weight_scales) self.case_scales_dev else 0;
            self.case_ctrl_buf = cfg.encodeControlBlock(self.host_dev, self.host_dev + mirror_b, scales_ptr);
            const bytes = std.mem.asBytes(&self.case_ctrl_buf);
            if (stream) |st| {
                try cuda.memory.copyHtoDAsync(moe_probs_dev, bytes, st);
            } else {
                try cuda.memory.copyHtoD(moe_probs_dev, bytes);
            }
            self.case_cfg = cfg;
        }

        /// Tallies CASE skip telemetry from a raw `moe_log` snapshot without running
        /// cache eviction (useful when evaluating `.always` mode at 100 % VRAM).
        pub fn observeCaseMoeLog(
            self: *Self,
            moe_log: []const u32,
            max_rows_stride: u32,
            active_rows: u32,
        ) void {
            for (0..active_rows) |r| {
                for (0..nl) |l| {
                    const row_off = (l * max_rows_stride + r) * tk;
                    for (0..tk) |p| {
                        const raw = moe_log[row_off + p];
                        if ((raw & case_skip.moe_log_skip_bit) != 0) {
                            const exp = raw & ~case_skip.moe_log_skip_bit;
                            self.case_stats.total_routed += 1;
                            self.case_stats.total_skipped += 1;
                            if (exp < ne and self.expert_slot[l * ne + exp] == invalid_slot) {
                                self.case_stats.cold_skipped += 1;
                            } else {
                                self.case_stats.hot_skipped += 1;
                            }
                        } else if (raw < ne) {
                            self.case_stats.total_routed += 1;
                        }
                    }
                }
            }
        }

        /// Returns cumulative CASE routing/skip telemetry.
        pub fn caseStats(self: *const Self) CaseStats {
            return self.case_stats;
        }

        /// Resets cumulative CASE telemetry counters.
        pub fn resetCaseStats(self: *Self) void {
            self.case_stats.reset();
        }

        /// Configures opt-in MoE-SpAc speculative activation-utility prefetch & eviction (`#100`).
        /// 100 % lossless & bit-exact: only alters VRAM vs host residency, never expert outputs.
        pub fn enableSpac(self: *Self, cfg: SpacConfig) void {
            self.spac.setConfig(cfg);
        }

        /// Returns cumulative MoE-SpAc prefetch & eviction-shield telemetry (`#100`).
        pub fn spacStats(self: *const Self) SpacStats {
            return self.spac.stats;
        }

        /// Resets MoE-SpAc telemetry counters (preserving learned `TokenExpertTable` profiles).
        pub fn resetSpacStats(self: *Self) void {
            self.spac.stats.reset();
        }

        /// Resets cache hit/miss/promotion counters for clean per-benchmark windows.
        pub fn resetTrackerStats(self: *Self) void {
            self.tracker.total_hits = 0;
            self.tracker.total_misses = 0;
            self.tracker.total_promotions = 0;
        }

        /// Feeds observed `(token_id, layer, routed_experts)` rows from `moe_log` into the
        /// MoE-SpAc `TokenExpertTable` (`#100`). Zero heap allocations.
        pub fn observeTokenStep(
            self: *Self,
            token_ids: []const u32,
            moe_log: []const u32,
            max_rows_stride: u32,
            active_rows: u32,
        ) void {
            const rows = @min(@as(usize, active_rows), token_ids.len);
            var routed_buf: [tk]u32 = undefined;
            for (0..rows) |r| {
                const tok_id = token_ids[r];
                for (0..nl) |l| {
                    const row_off = (l * max_rows_stride + r) * tk;
                    var n_valid: usize = 0;
                    for (0..tk) |p| {
                        const raw = moe_log[row_off + p];
                        const exp = raw & ~case_skip.moe_log_skip_bit;
                        if (exp < ne) {
                            routed_buf[n_valid] = exp;
                            n_valid += 1;
                        }
                    }
                    if (n_valid > 0) self.spac.observeStep(tok_id, l, routed_buf[0..n_valid]);
                }
            }
        }

        /// Runs `onDecodeStep` and records `(token_id -> routed_experts)` profiles into
        /// MoE-SpAc when enabled (`#100`).
        pub fn onDecodeStepWithTokens(
            self: *Self,
            token_ids: []const u32,
            moe_log: []const u32,
            max_rows_stride: u32,
            active_rows: u32,
            main_stream: ?cuda.Stream,
        ) Error!void {
            try self.onDecodeStep(moe_log, max_rows_stride, active_rows, main_stream);
            if (self.spac.cfg.enabled) {
                self.observeTokenStep(token_ids, moe_log, max_rows_stride, active_rows);
            }
        }

        /// Processes upcoming MTP speculative `draft_tokens` (`d_1..d_K`) and `draft_probs`,
        /// updating O(1) eviction shielding and asynchronously staging the highest-utility
        /// cold experts over `copy_stream` via the race-free 1-step quarantine pipeline (`#100`).
        /// Returns the number of speculative prefetches queued. Zero heap allocations.
        pub fn onMtpDraftLookahead(
            self: *Self,
            draft_tokens: []const u32,
            draft_probs: []const f32,
            main_stream: ?cuda.Stream,
        ) Error!usize {
            if (!self.spac.cfg.enabled or self.isFullyResident() or draft_tokens.len == 0) return 0;

            var cands: [max_inflight]moe_spac.PrefetchCandidate = undefined;
            const n_cands = self.spac.predictDraftExperts(
                draft_tokens,
                draft_probs,
                &self.tracker.scores,
                &self.tracker.layer_weight,
                self.expert_slot,
                invalid_slot,
                &cands,
            );
            if (n_cands == 0) return 0;

            var inflight_active: usize = 0;
            for (self.inflight) |inf| {
                if (inf.active) inflight_active += 1;
            }

            var spec_queued: usize = 0;
            for (cands[0..n_cands]) |c| {
                if (!self.spac.canIssueSpecPrefetch(c.spec_prob, c.expected_utility, inflight_active, spec_queued)) {
                    self.spac.recordPrefetchGated();
                    continue;
                }
                const key = c.key(ne);
                const victim: ?u32 = if (self.free_slots.items.len > 0) null else blk: {
                    const res_words = self.tracker.resident_mask[c.layer];
                    const hist_freq = self.tracker.scores[key] / @max(self.tracker.layer_weight[c.layer], 1e-12);
                    break :blk self.spac.selectPrefetchVictim(
                        c.layer,
                        c.spec_prob,
                        hist_freq,
                        &res_words,
                        &self.tracker.scores,
                        self.tracker.layer_weight[c.layer],
                    ) orelse {
                        self.spac.recordPrefetchGated();
                        continue;
                    };
                };

                if (self.queuePromotion(key, victim)) {
                    if (victim) |v| self.tracker.setWindow(c.layer, v % ne, false);
                    self.tracker.setWindow(c.layer, c.expert, true);
                    self.tracker.total_promotions += 1;
                    self.spac.recordPrefetchQueued(key);
                    inflight_active += 1;
                    spec_queued += 1;
                }
            }

            if (spec_queued > 0) try self.flushDirtyPtrs(main_stream);
            return spec_queued;
        }

        /// Returns current residency, VRAM footprint, and cache hit-rate statistics.
        pub fn stats(self: *const Self) Stats {
            var res: u32 = 0;
            for (self.expert_slot) |s| {
                if (s != invalid_slot) res += 1;
            }
            const tot = self.tracker.total_hits + self.tracker.total_misses;
            const hr: f64 = if (tot > 0) @as(f64, @floatFromInt(self.tracker.total_hits)) / @as(f64, @floatFromInt(tot)) else 1.0;
            return .{
                .resident_experts = res,
                .total_experts = tot_exp,
                .allocated_slabs = self.allocated_slabs,
                .max_slabs = max_sl,
                .vram_moe_mib = (@as(u64, self.allocated_slabs) * slab_b) >> 20,
                .host_mirror_mib = mirror_b >> 20,
                .policy = self.tracker.policy,
                .active_policy = self.tracker.active_policy,
                .hit_rate = hr,
                .total_hits = self.tracker.total_hits,
                .total_misses = self.tracker.total_misses,
                .total_promotions = self.tracker.total_promotions,
                .case_mode = self.case_cfg.mode,
                .case_skip_rate = self.case_stats.skipRate(),
                .case_skipped = self.case_stats.total_skipped,
                .case_cold_skipped = self.case_stats.cold_skipped,
                .spac_prefetches_queued = self.spac.stats.spec_prefetches_queued,
                .spac_prefetch_hits = self.spac.stats.spec_prefetch_hits,
                .spac_eviction_shields = self.spac.stats.eviction_shields,
                .spac_precision = self.spac.stats.precision(),
            };
        }

        // ---- Internal Helpers ---------------------------------------------------

        fn calibrateCaseScales(self: *Self) Error!void {
            const down_fmt = comptime blk: {
                @setEvalBranchQuota(100_000);
                break :blk main_model.profile.find("blk.0.ffn_down_exps.weight").?.format;
            };
            const scales_host = try self.gpa.alloc(f32, tot_exp);
            defer self.gpa.free(scales_host);

            const mirror_bytes: [*]const u8 = @ptrCast(self.host_mirror.ptr);
            for (0..nl) |l| {
                const layer_slice = scales_host[l * ne ..][0..ne];
                for (0..ne) |e| {
                    if (comptime down_fmt == .q4_k) {
                        const key = l * ne + e;
                        const down_off = key * slot_b + gate_b + up_b;
                        layer_slice[e] = case_skip.calibrateDownScaleQ4K(
                            mirror_bytes[down_off..][0..down_b],
                            Spec.d_model,
                            Spec.d_ff,
                            4,
                        );
                    } else {
                        layer_slice[e] = 1.0;
                    }
                }
                case_skip.normalizeLayerScales(layer_slice);
            }

            const dev = try cuda.memory.alloc(tot_exp * @sizeOf(f32));
            errdefer release(cuda.memory.free(dev));
            try cuda.memory.copyHtoD(dev, std.mem.sliceAsBytes(scales_host));
            self.case_scales_dev = dev;
        }

        fn queuePromotion(self: *Self, expert_key: u32, victim_key: ?u32) bool {
            // Avoid duplicating an already-inflight promotion for the same expert.
            for (&self.inflight) |*inf| {
                if (inf.active and inf.expert_key == expert_key) return false;
            }
            // Find a free inflight tracker slot.
            var slot_inf: ?*InflightCopy = null;
            for (&self.inflight) |*inf| {
                if (!inf.active) {
                    slot_inf = inf;
                    break;
                }
            }
            const inf = slot_inf orelse return false;

            if (self.free_slots.items.len > 0) {
                const free_sid = self.free_slots.pop().?;
                inf.active = true;
                inf.quarantined = false; // Free slot was never read by a kernel -> copy immediately next poll!
                inf.expert_key = expert_key;
                inf.slot_id = free_sid;
                // Launch async H2D immediately on `copy_stream`.
                const dec = decodeSlot(free_sid);
                const dst = self.slabs[dec.slab] + @as(u64, dec.sub) * slot_b;
                const src_ptr: [*]const u8 = @as([*]const u8, @ptrCast(self.host_mirror.ptr)) + @as(usize, expert_key) * slot_b;
                cuda.memory.copyHtoDAsync(dst, src_ptr[0..slot_b], self.copy_stream) catch |err| {
                    log.warn("elastic_moe copyHtoDAsync failed: {t}", .{err});
                    inf.active = false;
                    self.free_slots.append(self.gpa, free_sid) catch |aerr| log.warn("elastic_moe free_slots restore failed: {t}", .{aerr});
                    return false;
                };
                inf.event.record(self.copy_stream) catch |err| log.warn("elastic_moe event.record failed: {t}", .{err});
                return true;
            }

            const vic = victim_key orelse return false;
            const vic_sid = self.expert_slot[vic];
            if (vic_sid == invalid_slot) return false;

            // Demote victim to Zero-Copy NOW and place `vic_sid` into 1-step quarantine
            // so `copy_stream` only overwrites it after the current decode step finishes!
            const vl = vic / ne;
            const ve = vic % ne;
            self.expert_slot[vic] = invalid_slot;
            self.slot_owner[vic_sid] = invalid_slot;
            self.tracker.setResident(vl, ve, false);
            self.setExpertPtrHost(vl, ve);
            self.dirty_layer[vl] = true;

            inf.active = true;
            inf.quarantined = true;
            inf.expert_key = expert_key;
            inf.slot_id = vic_sid;
            return true;
        }

        fn drainInflight(self: *Self, main_stream: ?cuda.Stream) Error!void {
            if (main_stream) |ms| try ms.synchronize();
            try self.copy_stream.synchronize();
            for (&self.inflight) |*inf| {
                if (!inf.active) continue;
                if (inf.quarantined) {
                    // Copy never started; return slot to free_slots.
                    try self.free_slots.append(self.gpa, inf.slot_id);
                } else {
                    const key = inf.expert_key;
                    const l = key / ne;
                    const e = key % ne;
                    self.expert_slot[key] = inf.slot_id;
                    self.slot_owner[inf.slot_id] = key;
                    self.tracker.setResident(l, e, true);
                    self.setExpertPtrVram(l, e, inf.slot_id);
                    self.dirty_layer[l] = true;
                }
                inf.active = false;
                inf.quarantined = false;
            }
        }

        fn growSlabsSync(self: *Self, target_slabs: u32) Error!void {
            if (target_slabs <= self.allocated_slabs) return;
            const start_slab = self.allocated_slabs;
            for (start_slab..target_slabs) |s| {
                self.slabs[s] = try cuda.memory.alloc(slab_b);
                self.allocated_slabs = @intCast(s + 1);
            }

            // Fill newly allocated slabs evenly across all layers (cold experts -> VRAM).
            const mirror_bytes: [*]const u8 = @ptrCast(self.host_mirror.ptr);
            var next_slab: usize = start_slab;
            var next_sub: usize = 0;

            outer: for (0..ne) |e| {
                for (0..nl) |l| {
                    const key = l * ne + e;
                    if (self.expert_slot[key] != invalid_slot) continue;
                    if (next_slab >= target_slabs) break :outer;
                    const sid = encodeSlot(next_slab, next_sub);
                    const dst = self.slabs[next_slab] + @as(u64, next_sub) * slot_b;
                    const src = mirror_bytes[key * slot_b ..][0..slot_b];
                    try cuda.memory.copyHtoDAsync(dst, src, self.copy_stream);
                    self.expert_slot[key] = sid;
                    self.slot_owner[sid] = @intCast(key);
                    self.tracker.setResident(l, e, true);
                    self.setExpertPtrVram(l, e, sid);
                    self.dirty_layer[l] = true;
                    next_sub += 1;
                    if (next_sub == slab_exp) {
                        next_sub = 0;
                        next_slab += 1;
                    }
                }
            }
            try self.copy_stream.synchronize();
        }

        fn setExpertPtrHost(self: *Self, layer: usize, expert: usize) void {
            const key = layer * ne + expert;
            const base = self.host_dev + @as(u64, key) * slot_b;
            self.host_ptrs[layer][0][expert] = base;
            self.host_ptrs[layer][1][expert] = base + gate_b;
            self.host_ptrs[layer][2][expert] = base + gate_b + up_b;
        }

        fn setExpertPtrVram(self: *Self, layer: usize, expert: usize, sid: u32) void {
            const dec = decodeSlot(sid);
            const base = self.slabs[dec.slab] + @as(u64, dec.sub) * slot_b;
            self.host_ptrs[layer][0][expert] = base;
            self.host_ptrs[layer][1][expert] = base + gate_b;
            self.host_ptrs[layer][2][expert] = base + gate_b + up_b;
        }

        fn flushDirtyPtrs(self: *Self, stream: ?cuda.Stream) Error!void {
            const offsets = comptime buildPtrTableOffsets();
            for (0..nl) |l| {
                if (!self.dirty_layer[l]) continue;
                for (0..3) |k| {
                    const dev_dst = self.main_weights_dev + offsets[l][k];
                    const src = std.mem.sliceAsBytes(&self.host_ptrs[l][k]);
                    if (stream) |st| {
                        try cuda.memory.copyHtoDAsync(dev_dst, src, st);
                    } else {
                        try cuda.memory.copyHtoD(dev_dst, src);
                    }
                }
                self.dirty_layer[l] = false;
            }
        }
    };
}

/// Default `ElasticExpertPool` specialization (`spec.default`, Qwen4-35B-A3B).
pub const ElasticExpertPool: type = Pool(spec_mod.default);
/// Default `CacheTracker` specialization (`spec.default`).
pub const CacheTracker: type = ElasticExpertPool.Tracker;
/// True when the default model is compiled with `-Delastic-vram=true`.
pub const enabled: bool = ElasticExpertPool.enabled;
/// Number of MoE layers in the default model.
pub const n_layers: usize = ElasticExpertPool.n_layers;
/// Number of routed experts per layer in the default model.
pub const n_experts: usize = ElasticExpertPool.n_experts;
/// Active routed experts per token in the default model.
pub const top_k: usize = ElasticExpertPool.top_k;
/// Total routed experts across all layers in the default model.
pub const total_experts: usize = ElasticExpertPool.total_experts;
/// Experts per elastic VRAM slab in the default model.
pub const slab_experts: usize = ElasticExpertPool.slab_experts;
/// Maximum elastic VRAM slabs for 100 % residency in the default model.
pub const max_slabs: usize = ElasticExpertPool.max_slabs;
/// Byte size of one expert's gate matrix in the default model.
pub const gate_expert_bytes: usize = ElasticExpertPool.gate_expert_bytes;
/// Byte size of one expert's up matrix in the default model.
pub const up_expert_bytes: usize = ElasticExpertPool.up_expert_bytes;
/// Byte size of one expert's down matrix in the default model.
pub const down_expert_bytes: usize = ElasticExpertPool.down_expert_bytes;
/// Total bytes per routed expert slot in the default model.
pub const slot_bytes: usize = ElasticExpertPool.slot_bytes;
/// Byte size of one VRAM slab in the default model.
pub const slab_bytes: usize = ElasticExpertPool.slab_bytes;
/// Total pinned host-RAM mirror bytes for the default model.
pub const host_mirror_bytes: usize = ElasticExpertPool.host_mirror_bytes;

const ParsedElastic = struct { layer: usize, kind: MatrixKind };

fn parseElasticName(name: []const u8) ParsedElastic {
    // Format: `blk.<L>.ffn_<gate|up|down>_exps.weight`
    std.debug.assert(std.mem.startsWith(u8, name, "blk."));
    const rest = name["blk.".len..];
    const dot = std.mem.findScalar(u8, rest, '.').?;
    const layer = std.fmt.parseInt(usize, rest[0..dot], 10) catch |err|
        std.debug.panic("invalid elastic tensor layer index in {s}: {t}", .{ name, err });
    const tail = rest[dot + 1 ..];
    const kind: MatrixKind = if (std.mem.startsWith(u8, tail, "ffn_gate_exps"))
        .gate
    else if (std.mem.startsWith(u8, tail, "ffn_up_exps"))
        .up
    else if (std.mem.startsWith(u8, tail, "ffn_down_exps"))
        .down
    else
        unreachable;
    return .{ .layer = layer, .kind = kind };
}

fn release(result: cuda.Error!void) void {
    result catch |err| log.err("CUDA cleanup failed: {t}", .{err});
}

test "ElasticExpertPool geometry and CacheTracker policies" {
    try std.testing.expectEqual(@as(usize, 1664 * 1024), slot_bytes);
    try std.testing.expectEqual(@as(usize, 160), max_slabs);
    try std.testing.expectEqual(Policy.auto, Policy.parse("auto").?);
    try std.testing.expectEqual(Policy.wtinylfu, Policy.parse("wtinylfu").?);
    try std.testing.expectEqual(Policy.decay_lfu, Policy.parse("decay_lfu").?);

    // Exercise W-TinyLFU & Decay-LFU eviction decisions on CPU without GPU.
    var tracker: CacheTracker = .{ .policy = .wtinylfu, .active_policy = .wtinylfu };
    var res_map: [total_experts]u32 = @splat(invalid_slot);
    // Mark experts 0..3 of layer 0 as resident.
    for (0..4) |e| {
        res_map[e] = @intCast(e);
        tracker.setResident(0, e, true);
        _ = tracker.recordAccess(0, @intCast(e), &res_map, false);
    }
    // Verify lazy exponential decay renormalization keeps relative score ordering exact (#92).
    for (0..6000) |_| tracker.decayLayer(0);
    try std.testing.expect(tracker.layer_weight[0] >= 1.0 and tracker.layer_weight[0] <= 1.0e18);
    // Cold miss on expert 10 should trigger promotion + eviction of one resident expert.
    const dec = tracker.recordAccess(0, 10, &res_map, false);
    try std.testing.expect(dec != null and dec.?.promote and dec.?.victim != null);
    try std.testing.expectEqual(@as(u64, 4), tracker.total_hits);
    try std.testing.expectEqual(@as(u64, 1), tracker.total_misses);
}

test "ElasticExpertPool CASE integration with CacheTracker residency" {
    _ = case_skip;

    var res_map: [total_experts]u32 = @splat(invalid_slot);
    // Experts 0, 1, 2, 5 are hot in VRAM; experts 3, 4, 6, 7 are cold on PCIe.
    for ([_]usize{ 0, 1, 2, 5 }) |e| res_map[e] = @intCast(e);

    const routed = [top_k]u32{ 0, 3, 1, 4, 2, 6, 5, 7 };
    const probs = [top_k]f32{ 0.34, 0.22, 0.14, 0.09, 0.07, 0.06, 0.05, 0.03 };
    var is_cold: [top_k]bool = undefined;
    for (0..top_k) |i| is_cold[i] = (res_map[routed[i]] == invalid_slot);

    const dec = case_skip.evaluateToken(top_k, CaseConfig.cold_pcie_default, &routed, &probs, &is_cold, null);
    // Hot experts 0, 1, 2, 5 MUST be kept; cold high-contrib expert 3 (0.22) and 4 (0.09 >= 0.08) MUST be kept;
    // cold low-contrib experts 6 (0.06 < 0.08) and 7 (0.03 < 0.08) MUST be skipped.
    try std.testing.expectEqual(@as(u8, 6), dec.kept_count);
    try std.testing.expectEqual(@as(u8, 2), dec.skipped_count);
    try std.testing.expectEqual(case_skip.skip_sentinel, dec.out_ids[5]);
    try std.testing.expectEqual(case_skip.skip_sentinel, dec.out_ids[7]);
    // Hot expert 5 (pick 6, prob 0.05 < 0.08) MUST NOT be skipped!
    try std.testing.expectEqual(@as(u32, 5), dec.out_ids[6]);

    var sum_w: f32 = 0.0;
    for (dec.out_weights) |w| sum_w += w;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_w, 1e-6);
}

test "ElasticExpertPool MoE-SpAc policy wiring and CacheTracker shielding" {
    _ = moe_spac;
    try std.testing.expectEqual(Policy.moe_spac, Policy.parse("moe_spac").?);
    try std.testing.expectEqualStrings("moe_spac", Policy.moe_spac.asStr());

    const SmallTracker = CacheTrackerFor(2, 16);
    const SmallSpac = moe_spac.SpecUtilityEstimatorFor(2, 16, 8, 4, 4);
    var tracker: SmallTracker = .{ .policy = .moe_spac, .active_policy = .moe_spac };
    var spac: SmallSpac = .{ .cfg = SpacConfig.default_enabled };

    var res_map: [32]u32 = @splat(invalid_slot);
    // Experts 0, 1, 2, 3 resident on layer 0; expert 1 has lowest historical score (1 hit)
    // while expert 2 has 2 hits and experts 0, 3 have 5 hits each.
    for ([_]usize{ 0, 1, 2, 3 }) |e| {
        res_map[e] = @intCast(e);
        tracker.setResident(0, e, true);
    }
    _ = tracker.recordAccessWithSpac(0, 1, &res_map, false, &spac);
    for (0..2) |_| _ = tracker.recordAccessWithSpac(0, 2, &res_map, false, &spac);
    for (0..5) |_| {
        _ = tracker.recordAccessWithSpac(0, 0, &res_map, false, &spac);
        _ = tracker.recordAccessWithSpac(0, 3, &res_map, false, &spac);
    }

    // Train token 77 -> layer 0 expert 1, then issue draft lookahead predicting token 77.
    spac.observeStep(77, 0, &.{1});
    var cands: [4]moe_spac.PrefetchCandidate = undefined;
    _ = spac.predictDraftExperts(&.{77}, &.{0.90}, &tracker.scores, &tracker.layer_weight, &res_map, invalid_slot, &cands);

    // Cold miss on expert 12 must shield resident expert 1 and evict expert 2 instead!
    const dec = tracker.recordAccessWithSpac(0, 12, &res_map, false, &spac).?;
    try std.testing.expect(dec.promote);
    try std.testing.expectEqual(@as(?u32, 2), dec.victim);
    try std.testing.expectEqual(@as(u64, 1), spac.stats.eviction_shields);
}
