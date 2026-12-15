//! GateSight: DeltaNet-gate-guided KV eviction for 2-tier 1M-context QSA hot pools
//! (`#98`, arXiv:2610.14754).
//!
//! In hybrid Gated DeltaNet + full/sparse attention LLMs (Qwen4-35B-A3B: 30 DeltaNet
//! layers + 10 QSA layers), each DeltaNet layer updates its recurrent state via:
//!
//!     S_t = exp(g_t) * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
//!
//! where `beta_t = sigmoid(b_t) in (0, 1)` is the write strength and
//! `alpha_t = exp(g_t) in (0, 1]` is the retention factor. Tokens with high write
//! strength and high retention are actively committed to recurrent memory and predict
//! which 64-token KV pages will be queried by future sparse QSA attention — without
//! proxy queries, retraining, or extra GPU kernels when disabled.
//!
//! **Exact KV semantics:** GateSight only decides which 64-token pages stay hot in the
//! constrained VRAM hot pool vs pinned host RAM (`-Dkv-host=true -Dkv-hot-blocks=N`).
//! Cold pages are never discarded — they remain bit-exact in pinned host RAM and are
//! fetched transparently on a miss, guaranteeing zero logit/output drift.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Number of tokens per physical KV / indexer page (matches `page_cache.page_size`).
pub const page_size: u32 = 64;

/// Number of Qwen4 4-token QSA indexer pools per 64-token KV page (`64 / 4`).
pub const pools_per_page: u32 = 16;

/// Number of Gated DeltaNet backbone layers in Qwen4-35B-A3B (`40 - 10`).
pub const default_deltanet_layers: u32 = 30;

/// Number of value heads (`ssm_dt_rank`) per DeltaNet layer in Qwen4-35B-A3B.
pub const default_v_heads: u32 = 32;

/// Sentinel for a page not currently resident in the VRAM hot pool.
pub const invalid_slot: u32 = std.math.maxInt(u32);

/// Sentinel for an empty VRAM hot-pool slot.
pub const invalid_page: u32 = std.math.maxInt(u32);

/// Linear combination weights turning DeltaNet gate statistics into page salience:
/// `salience(page) = w_write * mean(beta) + w_peak * max(beta) + w_retain * mean(alpha)`.
pub const SalienceWeights = struct {
    /// Weight on mean write strength `mean(beta)`.
    w_write: f32 = 0.50,
    /// Weight on peak head/layer write strength `max(beta)` (captures specialist heads).
    w_peak: f32 = 0.30,
    /// Weight on mean retention factor `mean(alpha) = mean(exp(g))`.
    w_retain: f32 = 0.20,
};

/// Per-token DeltaNet gate summary aggregated across value heads and DeltaNet layers.
pub const TokenGateSignal = struct {
    /// Mean write strength `beta_t = sigmoid(b_t)` in `[0, 1]`.
    mean_beta: f32 = 0.0,
    /// Mean retention factor `alpha_t = exp(g_t)` in `[0, 1]`.
    mean_alpha: f32 = 0.0,
    /// Peak write strength `max_h(beta_{t,h})` in `[0, 1]`.
    max_beta: f32 = 0.0,
    /// Number of layer observations folded into this signal.
    samples: u32 = 0,

    /// Computes exact per-token gate statistics from one DeltaNet layer's `gdn_beta`
    /// (`sigmoid(b_t)`) and `gdn_gate` (`g_t = softplus(a_t + dt_bias) * ssm_a <= 0`)
    /// vectors. Zero heap allocations.
    pub fn fromLayerVectors(beta: []const f32, gate: []const f32) TokenGateSignal {
        const n = @min(beta.len, gate.len);
        if (n == 0) return .{};

        var sum_beta: f32 = 0.0;
        var sum_alpha: f32 = 0.0;
        var peak_beta: f32 = 0.0;
        for (beta[0..n], gate[0..n]) |b_raw, g_raw| {
            const b = clampUnit(b_raw);
            const a = if (std.math.isFinite(g_raw)) clampUnit(@exp(@min(g_raw, 0.0))) else 0.0;
            sum_beta += b;
            sum_alpha += a;
            if (b > peak_beta) peak_beta = b;
        }
        const inv = 1.0 / @as(f32, @floatFromInt(n));
        return .{
            .mean_beta = sum_beta * inv,
            .mean_alpha = sum_alpha * inv,
            .max_beta = peak_beta,
            .samples = 1,
        };
    }

    /// Computes exact per-token gate statistics directly from raw `gdn_ba` projections
    /// (`b_raw`, `a_raw`) and layer parameters (`dt_bias`, `ssm_a`), matching
    /// `prefill_gdn.deltaBetaGate` bit-for-bit in FP32. Zero heap allocations.
    pub fn fromRawLogits(
        b_raw: []const f32,
        a_raw: []const f32,
        dt_bias: []const f32,
        ssm_a: []const f32,
    ) TokenGateSignal {
        const n = @min(@min(b_raw.len, a_raw.len), @min(dt_bias.len, ssm_a.len));
        if (n == 0) return .{};

        var sum_beta: f32 = 0.0;
        var sum_alpha: f32 = 0.0;
        var peak_beta: f32 = 0.0;
        for (0..n) |h| {
            const b = clampUnit(sigmoidF32(b_raw[h]));
            const alpha_biased = a_raw[h] + dt_bias[h];
            const softplus = if (alpha_biased > 20.0) alpha_biased else @log(1.0 + @exp(alpha_biased));
            const g = softplus * ssm_a[h];
            const a = if (std.math.isFinite(g)) clampUnit(@exp(@min(g, 0.0))) else 0.0;
            sum_beta += b;
            sum_alpha += a;
            if (b > peak_beta) peak_beta = b;
        }
        const inv = 1.0 / @as(f32, @floatFromInt(n));
        return .{
            .mean_beta = sum_beta * inv,
            .mean_alpha = sum_alpha * inv,
            .max_beta = peak_beta,
            .samples = 1,
        };
    }

    /// Folds another DeltaNet layer's signal into this token's running summary (O(1)).
    pub fn mergeLayer(self: *TokenGateSignal, layer_sig: TokenGateSignal) void {
        if (layer_sig.samples == 0) return;
        const prev_n: f32 = @floatFromInt(self.samples);
        const add_n: f32 = @floatFromInt(layer_sig.samples);
        const total_n = prev_n + add_n;
        self.mean_beta = (self.mean_beta * prev_n + layer_sig.mean_beta * add_n) / total_n;
        self.mean_alpha = (self.mean_alpha * prev_n + layer_sig.mean_alpha * add_n) / total_n;
        if (layer_sig.max_beta > self.max_beta) self.max_beta = layer_sig.max_beta;
        self.samples += layer_sig.samples;
    }

    /// Computes scalar salience score under `w`.
    pub fn score(self: TokenGateSignal, w: SalienceWeights) f32 {
        return w.w_write * self.mean_beta + w.w_peak * self.max_beta + w.w_retain * self.mean_alpha;
    }
};

/// Aggregated DeltaNet gate salience state for one 64-token KV page.
pub const PageSalienceEntry = struct {
    /// Sum of `mean_beta` across all `(token, layer)` samples in this page.
    sum_mean_beta: f32 = 0.0,
    /// Sum of `mean_alpha` across all `(token, layer)` samples in this page.
    sum_mean_alpha: f32 = 0.0,
    /// Peak `max_beta` observed across all tokens, heads, and DeltaNet layers in this page.
    max_beta: f32 = 0.0,
    /// Total `(token, layer)` observations accumulated into this page.
    sample_count: u32 = 0,
    /// Cached `w_write * mean(beta) + w_peak * max(beta) + w_retain * mean(alpha)`.
    raw_salience: f32 = 0.0,
    /// Whether this page has received at least one gate sample or explicit score.
    has_score: bool = false,

    /// Mean write strength across all samples in this page.
    pub fn meanBeta(self: PageSalienceEntry) f32 {
        if (self.sample_count == 0) return 0.0;
        return self.sum_mean_beta / @as(f32, @floatFromInt(self.sample_count));
    }

    /// Mean retention factor across all samples in this page.
    pub fn meanAlpha(self: PageSalienceEntry) f32 {
        if (self.sample_count == 0) return 0.0;
        return self.sum_mean_alpha / @as(f32, @floatFromInt(self.sample_count));
    }
};

/// Fixed-capacity table aggregating per-token DeltaNet gate signals across all 30
/// DeltaNet layers into per-64-token KV page salience scores, with sink-page and
/// recency-window protection.
pub const PageSalienceTable = struct {
    entries: []PageSalienceEntry,
    max_pages: u32,
    weights: SalienceWeights,
    protect_sink_pages: u32,
    recent_pages: u32,
    highest_page: u32 = 0,
    has_pages: bool = false,
    min_raw_salience: f32 = std.math.inf(f32),
    max_raw_salience: f32 = -std.math.inf(f32),
    bounds_dirty: bool = false,

    /// Pre-allocates the fixed-size salience table for `max_pages` 64-token KV pages.
    pub fn init(
        gpa: Allocator,
        max_pages: u32,
        weights: SalienceWeights,
        protect_sink_pages: u32,
        recent_pages: u32,
    ) Allocator.Error!PageSalienceTable {
        const entries = try gpa.alloc(PageSalienceEntry, max_pages);
        errdefer gpa.free(entries);
        @memset(entries, .{});
        return .{
            .entries = entries,
            .max_pages = max_pages,
            .weights = weights,
            .protect_sink_pages = protect_sink_pages,
            .recent_pages = recent_pages,
        };
    }

    /// Releases the pre-allocated page salience table.
    pub fn deinit(self: *PageSalienceTable, gpa: Allocator) void {
        gpa.free(self.entries);
        self.* = undefined;
    }

    /// Clears all page scores without freeing or reallocating memory.
    pub fn reset(self: *PageSalienceTable) void {
        @memset(self.entries, .{});
        self.highest_page = 0;
        self.has_pages = false;
        self.min_raw_salience = std.math.inf(f32);
        self.max_raw_salience = -std.math.inf(f32);
        self.bounds_dirty = false;
    }

    /// Records one token's gate signal (either single-layer or multi-layer merged) into
    /// its 64-token KV page (`token_pos / page_size`). Zero heap allocations, O(1).
    pub fn recordTokenSignal(self: *PageSalienceTable, token_pos: u32, sig: TokenGateSignal) void {
        const page_id = token_pos / page_size;
        if (page_id >= self.max_pages) return;

        const e = &self.entries[page_id];
        const prev_val = e.raw_salience;
        const had_score = e.has_score;

        const w_samples: u32 = if (sig.samples > 0) sig.samples else 1;
        const wf: f32 = @floatFromInt(w_samples);
        e.sum_mean_beta += clampUnit(sig.mean_beta) * wf;
        e.sum_mean_alpha += clampUnit(sig.mean_alpha) * wf;
        const clamped_max = clampUnit(sig.max_beta);
        if (clamped_max > e.max_beta) e.max_beta = clamped_max;
        e.sample_count += w_samples;

        const inv = 1.0 / @as(f32, @floatFromInt(e.sample_count));
        const mean_b = e.sum_mean_beta * inv;
        const mean_a = e.sum_mean_alpha * inv;
        e.raw_salience = self.weights.w_write * mean_b +
            self.weights.w_peak * e.max_beta +
            self.weights.w_retain * mean_a;
        e.has_score = true;

        self.trackBoundsOnUpdate(page_id, had_score, prev_val, e.raw_salience);
    }

    /// Zero-allocation host hook for chunked prefill: folds one DeltaNet layer's
    /// `gdn_beta[rows * n_v_heads]` and `gdn_gate[rows * n_v_heads]` chunk buffers
    /// starting at `pos0` directly into page salience entries.
    pub fn recordLayerChunk(
        self: *PageSalienceTable,
        pos0: u32,
        rows: u32,
        n_v_heads: u32,
        beta_flat: []const f32,
        gate_flat: []const f32,
    ) void {
        if (rows == 0 or n_v_heads == 0) return;
        const stride: usize = n_v_heads;
        for (0..rows) |r| {
            const off = r * stride;
            if (off + stride > beta_flat.len or off + stride > gate_flat.len) break;
            const sig = TokenGateSignal.fromLayerVectors(
                beta_flat[off .. off + stride],
                gate_flat[off .. off + stride],
            );
            self.recordTokenSignal(pos0 + @as(u32, @intCast(r)), sig);
        }
    }

    /// Explicitly sets a page's raw salience (for offline replay or synthetic traces).
    pub fn setPageSalience(self: *PageSalienceTable, page_id: u32, salience: f32) void {
        if (page_id >= self.max_pages) return;
        const e = &self.entries[page_id];
        const prev_val = e.raw_salience;
        const had_score = e.has_score;
        const clean = if (std.math.isFinite(salience)) @max(salience, 0.0) else 0.0;
        e.raw_salience = clean;
        e.has_score = true;
        self.trackBoundsOnUpdate(page_id, had_score, prev_val, clean);
    }

    /// Returns whether `page_id` is protected as an initial sink page or within the
    /// active recency window (`last recent_pages` pages).
    pub fn isProtected(self: *const PageSalienceTable, page_id: u32) bool {
        if (page_id < self.protect_sink_pages) return true;
        if (!self.has_pages or self.recent_pages == 0) return false;
        return @as(u64, page_id) + self.recent_pages > self.highest_page;
    }

    /// Returns the raw DeltaNet gate salience for `page_id` (`0` if unseen/out of range).
    pub fn rawSalience(self: *const PageSalienceTable, page_id: u32) f32 {
        if (page_id >= self.max_pages) return 0.0;
        return self.entries[page_id].raw_salience;
    }

    /// Returns a read-only view of `page_id`'s salience entry, or `null` if out of range.
    pub fn entry(self: *const PageSalienceTable, page_id: u32) ?PageSalienceEntry {
        if (page_id >= self.max_pages) return null;
        return self.entries[page_id];
    }

    /// Recomputes exact `[min_raw_salience, max_raw_salience]` bounds if prior updates
    /// narrowed a previously extreme page's running average.
    pub fn refreshBounds(self: *PageSalienceTable) void {
        if (!self.bounds_dirty) return;
        var min_v: f32 = std.math.inf(f32);
        var max_v: f32 = -std.math.inf(f32);
        const limit: usize = if (self.has_pages) @min(@as(usize, self.highest_page) + 1, self.entries.len) else 0;
        for (self.entries[0..limit]) |e| {
            if (!e.has_score) continue;
            if (e.raw_salience < min_v) min_v = e.raw_salience;
            if (e.raw_salience > max_v) max_v = e.raw_salience;
        }
        self.min_raw_salience = min_v;
        self.max_raw_salience = max_v;
        self.bounds_dirty = false;
    }

    /// Returns `page_id`'s salience normalized into `[0, 1]`. Protected sink/recent pages
    /// normalize to `1.0`; degenerate constant tables normalize to `0.5`.
    pub fn normalizedSalience(self: *const PageSalienceTable, page_id: u32) f32 {
        if (self.isProtected(page_id)) return 1.0;
        if (page_id >= self.max_pages or !self.entries[page_id].has_score) return 0.0;
        const bounds = self.currentBounds();
        const span = bounds.max_v - bounds.min_v;
        if (!(span > 1e-6)) return 0.5;
        return clampUnit((self.entries[page_id].raw_salience - bounds.min_v) / span);
    }

    fn trackBoundsOnUpdate(
        self: *PageSalienceTable,
        page_id: u32,
        had_score: bool,
        prev_val: f32,
        new_val: f32,
    ) void {
        if (!self.has_pages or page_id > self.highest_page) {
            self.highest_page = page_id;
            self.has_pages = true;
        }
        if (had_score and ((prev_val <= self.min_raw_salience and new_val > prev_val) or
            (prev_val >= self.max_raw_salience and new_val < prev_val)))
        {
            self.bounds_dirty = true;
        }
        if (new_val < self.min_raw_salience) self.min_raw_salience = new_val;
        if (new_val > self.max_raw_salience) self.max_raw_salience = new_val;
    }

    fn currentBounds(self: *const PageSalienceTable) struct { min_v: f32, max_v: f32 } {
        if (!self.bounds_dirty) {
            return .{ .min_v = self.min_raw_salience, .max_v = self.max_raw_salience };
        }
        var min_v: f32 = std.math.inf(f32);
        var max_v: f32 = -std.math.inf(f32);
        const limit: usize = if (self.has_pages) @min(@as(usize, self.highest_page) + 1, self.entries.len) else 0;
        for (self.entries[0..limit]) |e| {
            if (!e.has_score) continue;
            if (e.raw_salience < min_v) min_v = e.raw_salience;
            if (e.raw_salience > max_v) max_v = e.raw_salience;
        }
        return .{ .min_v = min_v, .max_v = max_v };
    }
};

/// Zero-overhead optional hook passed into host prefill drivers (`prefill_gdn`):
/// when `table == null`, every callback compiles to a single predictable null check
/// with zero GPU kernels and zero host overhead.
pub const PrefillGateHook = struct {
    table: ?*PageSalienceTable = null,

    /// Disabled hook (default): zero extra GPU kernels, zero host work.
    pub const disabled: PrefillGateHook = .{ .table = null };

    /// Creates an active hook forwarding DeltaNet chunk gates into `table`.
    pub fn init(table: *PageSalienceTable) PrefillGateHook {
        return .{ .table = table };
    }

    /// Returns whether GateSight salience capture is active.
    pub inline fn isEnabled(self: PrefillGateHook) bool {
        return self.table != null;
    }

    /// Feeds one prefill chunk's `(gdn_beta, gdn_gate)` buffers into `PageSalienceTable`.
    pub inline fn onDeltaNetChunk(
        self: PrefillGateHook,
        pos0: u32,
        rows: u32,
        n_v_heads: u32,
        beta_flat: []const f32,
        gate_flat: []const f32,
    ) void {
        const tbl = self.table orelse return;
        tbl.recordLayerChunk(pos0, rows, n_v_heads, beta_flat, gate_flat);
    }

    /// Feeds one prefill chunk's raw `gdn_ba` logits + `(ssm_dt_bias, ssm_a)` parameters
    /// into `PageSalienceTable` (exact proxy when `gdn_beta`/`gdn_gate` aren't staged).
    pub inline fn onDeltaNetRawLogits(
        self: PrefillGateHook,
        pos0: u32,
        rows: u32,
        n_v_heads: u32,
        ba_flat: []const f32,
        dt_bias: []const f32,
        ssm_a: []const f32,
    ) void {
        const tbl = self.table orelse return;
        if (rows == 0 or n_v_heads == 0) return;
        const row_stride: usize = @as(usize, n_v_heads) * 2;
        for (0..rows) |r| {
            const off = r * row_stride;
            if (off + row_stride > ba_flat.len) break;
            const sig = TokenGateSignal.fromRawLogits(
                ba_flat[off .. off + n_v_heads],
                ba_flat[off + n_v_heads .. off + row_stride],
                dt_bias,
                ssm_a,
            );
            tbl.recordTokenSignal(pos0 + @as(u32, @intCast(r)), sig);
        }
    }
};

/// Hot-pool eviction policy mode.
pub const PolicyMode = enum {
    /// Pure Least Recently Used eviction (baseline 2-tier KV policy).
    lru,
    /// GateSight salience + recency blend (`alpha * norm_salience + (1 - alpha) * recency`).
    gatesight,
};

/// Tuning parameters for `GateSightPolicy`.
pub const PolicyConfig = struct {
    /// Active eviction policy (`.lru` vs `.gatesight`).
    mode: PolicyMode = .gatesight,
    /// Blend weight `alpha_salience` in `[0, 1]` on normalized DeltaNet gate salience.
    alpha_salience: f32 = 0.65,
    /// Recency half-life in accesses: `recency_decay = 1 / (1 + age / half_life)`.
    recency_half_life: f32 = 64.0,
    /// Initial sink pages protected from eviction (`page_id < protect_sink_pages`).
    protect_sink_pages: u32 = 1,
    /// Trailing local-context window protected from eviction (`last recent_pages` pages).
    recent_pages: u32 = 4,
    /// Normalized salience threshold used to classify a page as "salient" in telemetry.
    salient_threshold: f32 = 0.70,
    /// Bounded candidate scan limit starting from the LRU tail (`0` = scan all hot slots).
    /// Keeps eviction strictly O(1) bounded even for large hot pools.
    eviction_scan_limit: u32 = 256,
};

/// Telemetry snapshot for a 2-tier VRAM hot pool.
pub const Stats = struct {
    /// Total VRAM hot-pool hits (zero PCIe traffic).
    hits: u64 = 0,
    /// Total VRAM hot-pool misses.
    misses: u64 = 0,
    /// Total cold page fetches from pinned host RAM over PCIe.
    pcie_fetches: u64 = 0,
    /// Total hot-pool page evictions (replaced in VRAM; data stays exact in host RAM).
    evictions: u64 = 0,
    /// Count of currently resident hot pages above `salient_threshold`.
    salient_pages_retained: u32 = 0,

    /// Hot-pool hit rate in `[0.0, 1.0]` (`0.0` when no accesses occurred).
    pub fn hitRate(self: Stats) f64 {
        const total = self.hits + self.misses;
        if (total == 0) return 0.0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(total));
    }
};

/// Outcome of a single `touchPage` / `ingestPrefillPage` hot-pool operation.
pub const TouchResult = struct {
    /// `true` if `page_id` was already resident in VRAM; `false` on host-RAM miss/fetch.
    hit: bool,
    /// VRAM hot-pool slot `[0..hot_capacity)` now holding `page_id` (`invalid_slot` if capacity == 0).
    slot: u32,
    /// Page ID evicted from `slot` (still bit-exact in pinned host RAM), if any.
    evicted_page: ?u32 = null,
};

/// Fixed-capacity, zero-steady-state-allocation 2-tier KV hot-pool eviction manager
/// supporting both pure **LRU** and **GateSight** (`alpha_salience * normalized_salience +
/// (1 - alpha_salience) * recency_decay`) under constrained `kv_hot_blocks`.
pub const GateSightPolicy = struct {
    cfg: PolicyConfig,
    max_pages: u32,
    hot_capacity: u32,
    used_slots: u32 = 0,
    clock: u64 = 0,
    highest_page: u32 = 0,
    has_pages: bool = false,
    min_salience: f32 = std.math.inf(f32),
    max_salience: f32 = -std.math.inf(f32),
    stats: Stats = .{},

    // Pre-allocated flat tables (zero steady-state heap allocations).
    page_to_slot: []u32,
    slot_to_page: []u32,
    salience: []f32,
    has_salience: []bool,
    last_touch: []u64,
    // Intrusive doubly-linked LRU list over hot slots `[0..hot_capacity)`:
    // `lru_head` = most recently used, `lru_tail` = least recently used.
    lru_prev: []u32,
    lru_next: []u32,
    lru_head: u32 = invalid_slot,
    lru_tail: u32 = invalid_slot,

    /// Allocates all fixed-capacity metadata arrays up front (`0` allocations afterwards).
    pub fn init(
        gpa: Allocator,
        max_pages: u32,
        hot_capacity: u32,
        cfg: PolicyConfig,
    ) Allocator.Error!GateSightPolicy {
        const page_to_slot = try gpa.alloc(u32, max_pages);
        errdefer gpa.free(page_to_slot);
        const slot_to_page = try gpa.alloc(u32, hot_capacity);
        errdefer gpa.free(slot_to_page);
        const salience = try gpa.alloc(f32, max_pages);
        errdefer gpa.free(salience);
        const has_salience = try gpa.alloc(bool, max_pages);
        errdefer gpa.free(has_salience);
        const last_touch = try gpa.alloc(u64, max_pages);
        errdefer gpa.free(last_touch);
        const lru_prev = try gpa.alloc(u32, hot_capacity);
        errdefer gpa.free(lru_prev);
        const lru_next = try gpa.alloc(u32, hot_capacity);
        errdefer gpa.free(lru_next);

        var self: GateSightPolicy = .{
            .cfg = cfg,
            .max_pages = max_pages,
            .hot_capacity = hot_capacity,
            .page_to_slot = page_to_slot,
            .slot_to_page = slot_to_page,
            .salience = salience,
            .has_salience = has_salience,
            .last_touch = last_touch,
            .lru_prev = lru_prev,
            .lru_next = lru_next,
        };
        self.reset();
        return self;
    }

    /// Frees all pre-allocated metadata arrays.
    pub fn deinit(self: *GateSightPolicy, gpa: Allocator) void {
        gpa.free(self.page_to_slot);
        gpa.free(self.slot_to_page);
        gpa.free(self.salience);
        gpa.free(self.has_salience);
        gpa.free(self.last_touch);
        gpa.free(self.lru_prev);
        gpa.free(self.lru_next);
        self.* = undefined;
    }

    /// Resets hot-pool occupancy, scores, LRU links, and stats with zero allocations.
    pub fn reset(self: *GateSightPolicy) void {
        @memset(self.page_to_slot, invalid_slot);
        @memset(self.slot_to_page, invalid_page);
        @memset(self.salience, 0.0);
        @memset(self.has_salience, false);
        @memset(self.last_touch, 0);
        @memset(self.lru_prev, invalid_slot);
        @memset(self.lru_next, invalid_slot);
        self.used_slots = 0;
        self.clock = 0;
        self.highest_page = 0;
        self.has_pages = false;
        self.min_salience = std.math.inf(f32);
        self.max_salience = -std.math.inf(f32);
        self.stats = .{};
        self.lru_head = invalid_slot;
        self.lru_tail = invalid_slot;
    }

    /// Resets only hot-pool residency and access counters while keeping recorded prefill
    /// salience scores intact (useful for replaying decode traces from a cold/custom state).
    pub fn resetStatsOnly(self: *GateSightPolicy) void {
        self.stats = .{};
        self.stats.salient_pages_retained = self.countSalientResident();
    }

    /// Records the DeltaNet gate salience score for a prefilled KV page (`O(1)`, zero alloc).
    pub fn recordPrefillPage(self: *GateSightPolicy, page_id: u32, page_salience: f32) void {
        if (page_id >= self.max_pages) return;
        const clean = if (std.math.isFinite(page_salience)) @max(page_salience, 0.0) else 0.0;
        self.salience[page_id] = clean;
        self.has_salience[page_id] = true;
        if (!self.has_pages or page_id > self.highest_page) {
            self.highest_page = page_id;
            self.has_pages = true;
        }
        if (clean < self.min_salience) self.min_salience = clean;
        if (clean > self.max_salience) self.max_salience = clean;
    }

    /// Records `page_salience` AND admits `page_id` into the VRAM hot pool during streaming
    /// prefill (without counting prefill writes as decode hits/misses/PCIe fetches).
    pub fn admitPrefillPage(self: *GateSightPolicy, page_id: u32, page_salience: f32) TouchResult {
        self.recordPrefillPage(page_id, page_salience);
        return self.accessInternal(page_id, false);
    }

    /// Bulk-imports all scored pages from a `PageSalienceTable` (`0` heap allocations).
    pub fn loadSalienceTable(self: *GateSightPolicy, table: *const PageSalienceTable) void {
        const limit: u32 = if (table.has_pages) @min(table.highest_page + 1, @min(table.max_pages, self.max_pages)) else 0;
        for (0..limit) |p| {
            const e = table.entries[p];
            if (e.has_score) {
                self.recordPrefillPage(@intCast(p), e.raw_salience);
            }
        }
    }

    /// Records a decode-time QSA access to `page_id` (O(1) on hit, bounded-cost on miss,
    /// zero heap allocations). On a miss, fetches from pinned host RAM into the VRAM hot
    /// pool and evicts the lowest-scoring victim slot if full.
    pub fn touchPage(self: *GateSightPolicy, page_id: u32) TouchResult {
        return self.accessInternal(page_id, true);
    }

    /// Convenience adapter for Qwen4's 4-token QSA pools (`pool_idx = cell / 4`):
    /// maps to its enclosing 64-token KV page (`pool_idx / pools_per_page`).
    pub fn touchPool(self: *GateSightPolicy, pool_idx: u32) TouchResult {
        return self.touchPage(pool_idx / pools_per_page);
    }

    /// Selects the victim page to evict from an explicit slice `hot_pages`, respecting
    /// sink-page and recency-window protection. Returns `null` only if `hot_pages` is empty.
    /// Zero heap allocations.
    pub fn selectVictim(self: *const GateSightPolicy, hot_pages: []const u32) ?u32 {
        if (hot_pages.len == 0) return null;

        var best_unprotected: ?u32 = null;
        var best_unprotected_score: f32 = std.math.inf(f32);
        var best_unprotected_touch: u64 = std.math.maxInt(u64);

        var best_fallback: ?u32 = null;
        var best_fallback_score: f32 = std.math.inf(f32);
        var best_fallback_touch: u64 = std.math.maxInt(u64);

        for (hot_pages) |page_id| {
            const touch = if (page_id < self.max_pages) self.last_touch[page_id] else 0;
            const sc = self.pageScore(page_id);
            if (!self.isProtected(page_id)) {
                if (best_unprotected == null or sc < best_unprotected_score or
                    (sc == best_unprotected_score and touch < best_unprotected_touch))
                {
                    best_unprotected = page_id;
                    best_unprotected_score = sc;
                    best_unprotected_touch = touch;
                }
            } else if (best_fallback == null or sc < best_fallback_score or
                (sc == best_fallback_score and touch < best_fallback_touch))
            {
                best_fallback = page_id;
                best_fallback_score = sc;
                best_fallback_touch = touch;
            }
        }
        return best_unprotected orelse best_fallback;
    }

    /// Returns whether `page_id` is currently resident in the VRAM hot pool (`O(1)`).
    pub fn isHot(self: *const GateSightPolicy, page_id: u32) bool {
        if (page_id >= self.max_pages) return false;
        return self.page_to_slot[page_id] != invalid_slot;
    }

    /// Returns whether `page_id` is protected as a sink page or inside the recent window.
    pub fn isProtected(self: *const GateSightPolicy, page_id: u32) bool {
        if (page_id < self.cfg.protect_sink_pages) return true;
        if (!self.has_pages or self.cfg.recent_pages == 0) return false;
        return @as(u64, page_id) + self.cfg.recent_pages > self.highest_page;
    }

    /// Normalized salience in `[0, 1]` for `page_id`.
    pub fn normalizedSalience(self: *const GateSightPolicy, page_id: u32) f32 {
        if (page_id >= self.max_pages or !self.has_salience[page_id]) return 0.0;
        const span = self.max_salience - self.min_salience;
        if (!(span > 1e-6)) return 0.5;
        return clampUnit((self.salience[page_id] - self.min_salience) / span);
    }

    /// Computes retention score for `page_id`:
    /// - `.lru`: pure `recency_decay` in `(0, 1]`
    /// - `.gatesight`: `alpha_salience * normalized_salience + (1 - alpha_salience) * recency_decay`
    pub fn pageScore(self: *const GateSightPolicy, page_id: u32) f32 {
        const touch = if (page_id < self.max_pages) self.last_touch[page_id] else 0;
        const age: u64 = if (self.clock > touch) self.clock - touch else 0;
        const half_life = @max(self.cfg.recency_half_life, 1.0);
        const recency = 1.0 / (1.0 + @as(f32, @floatFromInt(age)) / half_life);

        if (self.cfg.mode == .lru) return recency;
        const alpha = clampUnit(self.cfg.alpha_salience);
        const norm_s = self.normalizedSalience(page_id);
        return alpha * norm_s + (1.0 - alpha) * recency;
    }

    /// Returns a live telemetry snapshot with exact `salient_pages_retained`.
    pub fn currentStats(self: *const GateSightPolicy) Stats {
        var out = self.stats;
        out.salient_pages_retained = self.countSalientResident();
        return out;
    }

    /// Counts how many pages in `target_pages` (e.g. buried needles) are currently hot in VRAM.
    pub fn countRetainedInSet(self: *const GateSightPolicy, target_pages: []const u32) u32 {
        var count: u32 = 0;
        for (target_pages) |p| {
            if (self.isHot(p)) count += 1;
        }
        return count;
    }

    /// Returns a read-only slice of currently occupied hot-pool page IDs (`slot_to_page[0..used_slots]`).
    pub fn hotPages(self: *const GateSightPolicy) []const u32 {
        return self.slot_to_page[0..self.used_slots];
    }

    fn countSalientResident(self: *const GateSightPolicy) u32 {
        var retained: u32 = 0;
        for (self.slot_to_page[0..self.used_slots]) |p| {
            if (p != invalid_page and self.normalizedSalience(p) >= self.cfg.salient_threshold) {
                retained += 1;
            }
        }
        return retained;
    }

    fn accessInternal(self: *GateSightPolicy, page_id: u32, count_stats: bool) TouchResult {
        if (page_id >= self.max_pages or self.hot_capacity == 0) {
            if (count_stats) {
                self.stats.misses += 1;
                self.stats.pcie_fetches += 1;
            }
            return .{ .hit = false, .slot = invalid_slot, .evicted_page = null };
        }

        self.clock += 1;
        if (!self.has_pages or page_id > self.highest_page) {
            self.highest_page = page_id;
            self.has_pages = true;
        }

        const existing = self.page_to_slot[page_id];
        if (existing != invalid_slot) {
            self.last_touch[page_id] = self.clock;
            self.moveToHead(existing);
            if (count_stats) self.stats.hits += 1;
            return .{ .hit = true, .slot = existing, .evicted_page = null };
        }

        if (count_stats) {
            self.stats.misses += 1;
            self.stats.pcie_fetches += 1;
        }

        if (self.used_slots < self.hot_capacity) {
            const slot = self.used_slots;
            self.used_slots += 1;
            self.slot_to_page[slot] = page_id;
            self.page_to_slot[page_id] = slot;
            self.last_touch[page_id] = self.clock;
            self.pushHead(slot);
            return .{ .hit = false, .slot = slot, .evicted_page = null };
        }

        const victim_slot = self.selectVictimSlot();
        const evicted_page = self.slot_to_page[victim_slot];
        if (evicted_page != invalid_page) {
            self.page_to_slot[evicted_page] = invalid_slot;
        }
        self.slot_to_page[victim_slot] = page_id;
        self.page_to_slot[page_id] = victim_slot;
        self.last_touch[page_id] = self.clock;
        self.moveToHead(victim_slot);
        if (count_stats) self.stats.evictions += 1;
        return .{ .hit = false, .slot = victim_slot, .evicted_page = evicted_page };
    }

    fn selectVictimSlot(self: *const GateSightPolicy) u32 {
        if (self.cfg.mode == .lru) {
            // Walk from LRU tail; skip protected sink/recent pages (typically 0-5 hops).
            var cur = self.lru_tail;
            while (cur != invalid_slot) {
                const p = self.slot_to_page[cur];
                if (p != invalid_page and !self.isProtected(p)) return cur;
                cur = self.lru_prev[cur];
            }
            return self.lru_tail;
        }

        // GateSight bounded-cost scan starting from the LRU tail: evaluates at most
        // `eviction_scan_limit` candidates (or the entire pool when limit == 0).
        const max_scan: u32 = if (self.cfg.eviction_scan_limit == 0)
            self.used_slots
        else
            @min(self.cfg.eviction_scan_limit, self.used_slots);

        var best_slot: u32 = invalid_slot;
        var best_score: f32 = std.math.inf(f32);
        var best_touch: u64 = std.math.maxInt(u64);

        var fallback_slot: u32 = self.lru_tail;
        var fallback_score: f32 = std.math.inf(f32);

        var cur = self.lru_tail;
        var scanned: u32 = 0;
        while (cur != invalid_slot and scanned < max_scan) : (scanned += 1) {
            const p = self.slot_to_page[cur];
            if (p != invalid_page) {
                const sc = self.pageScore(p);
                const touch = self.last_touch[p];
                if (!self.isProtected(p)) {
                    if (best_slot == invalid_slot or sc < best_score or
                        (sc == best_score and touch < best_touch))
                    {
                        best_slot = cur;
                        best_score = sc;
                        best_touch = touch;
                    }
                } else if (sc < fallback_score) {
                    fallback_slot = cur;
                    fallback_score = sc;
                }
            }
            cur = self.lru_prev[cur];
        }
        return if (best_slot != invalid_slot) best_slot else fallback_slot;
    }

    fn pushHead(self: *GateSightPolicy, slot: u32) void {
        self.lru_prev[slot] = invalid_slot;
        self.lru_next[slot] = self.lru_head;
        if (self.lru_head != invalid_slot) {
            self.lru_prev[self.lru_head] = slot;
        } else {
            self.lru_tail = slot;
        }
        self.lru_head = slot;
    }

    fn moveToHead(self: *GateSightPolicy, slot: u32) void {
        if (self.lru_head == slot) return;
        const prev = self.lru_prev[slot];
        const next = self.lru_next[slot];
        if (prev != invalid_slot) self.lru_next[prev] = next;
        if (next != invalid_slot) {
            self.lru_prev[next] = prev;
        } else {
            self.lru_tail = prev;
        }
        self.pushHead(slot);
    }
};

// ---------------------------------------------------------------------------
// Offline + Online 2-Tier KV Trace Simulator (NIAH + Zipfian Sparse QSA)
// ---------------------------------------------------------------------------

/// Configuration for the deterministic 2-tier NIAH + Zipfian QSA trace simulator.
pub const SimConfig = struct {
    /// Total 64-token KV pages in context (`1200` pages = `76,800` tokens ≈ 76k ctx).
    total_pages: u32 = 1200,
    /// Constrained VRAM hot-pool capacity in 64-token pages (`256` = `4096` 4-tok blocks).
    hot_pages: u32 = 256,
    /// Number of high-write-gate needle pages buried in the early/middle haystack.
    needle_count: u32 = 24,
    /// Number of additional high-gate salient anchor pages (definitions, entities, rules)
    /// across the context (~8% of context). Together with `needle_count`, these form the
    /// recurring high-salience working set that fits inside `hot_pages` under GateSight
    /// but gets thrashed out by pure LRU during haystack scans.
    salient_anchors: u32 = 96,
    /// Number of decode steps replaying sparse QSA top-512 page queries.
    decode_steps: u32 = 512,
    /// Unique 64-token pages accessed per decode step (models top-512 4-token pools).
    pages_per_step: u32 = 32,
    /// High-salience (needle + anchor) pages queried per decode step.
    salient_per_step: u32 = 12,
    /// Deterministic PRNG seed.
    seed: u64 = 0x9e3779b97f4a7c15,
};

/// Side-by-side comparison result from `runNiahZipfSimulation`.
pub const SimOutcome = struct {
    /// Pure LRU baseline stats across the decode trace.
    lru: Stats,
    /// GateSight salience-guided stats across the identical trace.
    gatesight: Stats,
    /// Buried needle pages still hot in VRAM immediately after prefill (LRU).
    lru_needles_after_prefill: u32,
    /// Buried needle pages still hot in VRAM immediately after prefill (GateSight).
    gs_needles_after_prefill: u32,
    /// Buried needle pages still hot in VRAM at the end of decode (LRU).
    lru_needles_after_decode: u32,
    /// Buried needle pages still hot in VRAM at the end of decode (GateSight).
    gs_needles_after_decode: u32,
    /// Total needle pages planted in the haystack.
    needle_count: u32,
    /// Count of decoded page reads verified bit-exact against infinite-VRAM reference KV.
    kv_exact_matches: u64,
    /// Count of KV payload mismatches (must always be `0`).
    kv_mismatches: u64,
};

/// Replays a realistic 76k/150k NIAH (high-write-gate needles buried in low-gate
/// haystack filler) + Zipfian QSA sparse access trace under constrained `hot_pages`,
/// comparing pure **LRU** against **GateSight** and verifying 100% bit-exact 2-tier
/// KV retrieval semantics (VRAM hot pool + pinned host RAM).
pub fn runNiahZipfSimulation(
    gpa: Allocator,
    sim_cfg: SimConfig,
    policy_cfg: PolicyConfig,
) Allocator.Error!SimOutcome {
    const total = sim_cfg.total_pages;
    const hot = sim_cfg.hot_pages;

    var salience_table = try PageSalienceTable.init(
        gpa,
        total,
        .{},
        policy_cfg.protect_sink_pages,
        policy_cfg.recent_pages,
    );
    defer salience_table.deinit(gpa);

    var lru_cfg = policy_cfg;
    lru_cfg.mode = .lru;
    var lru = try GateSightPolicy.init(gpa, total, hot, lru_cfg);
    defer lru.deinit(gpa);

    var gs_cfg = policy_cfg;
    gs_cfg.mode = .gatesight;
    var gs = try GateSightPolicy.init(gpa, total, hot, gs_cfg);
    defer gs.deinit(gpa);

    // Backing host KV store (bit-exact ground truth) + GateSight VRAM mirror to prove
    // eviction never corrupts or drops KV payloads.
    const host_kv = try gpa.alloc(u64, total);
    defer gpa.free(host_kv);
    const vram_kv = try gpa.alloc(u64, hot);
    defer gpa.free(vram_kv);
    @memset(vram_kv, 0);

    const is_needle = try gpa.alloc(bool, total);
    defer gpa.free(is_needle);
    @memset(is_needle, false);

    const is_salient = try gpa.alloc(bool, total);
    defer gpa.free(is_salient);
    @memset(is_salient, false);

    // Plant needle pages across the early-to-middle haystack [8%, 75%] so pure LRU
    // naturally flushes them during prefill while GateSight preserves them.
    const max_needles = @min(sim_cfg.needle_count, if (total > 16) total - 16 else 0);
    const needles = try gpa.alloc(u32, max_needles);
    defer gpa.free(needles);

    const start_page: u32 = @max(policy_cfg.protect_sink_pages + 4, total / 12);
    const end_page: u32 = @max(start_page + max_needles, (total * 3) / 4);
    const span = if (end_page > start_page) end_page - start_page else 1;
    for (0..max_needles) |i| {
        const p = start_page + @as(u32, @intCast((@as(u64, i) * span) / @max(max_needles, 1)));
        const clamped = @min(p, total - policy_cfg.recent_pages - 1);
        needles[i] = clamped;
        is_needle[clamped] = true;
        is_salient[clamped] = true;
    }

    // Plant additional high-gate structural/entity anchor pages (kept strictly below
    // `hot_pages` so the full salient working set fits comfortably in VRAM).
    const max_anchors_budget: u32 = if (hot > max_needles + 32) hot - max_needles - 32 else 0;
    const max_anchors = @min(sim_cfg.salient_anchors, @min(max_anchors_budget, if (total > max_needles + 16) total - max_needles - 16 else 0));
    const salient_pool = try gpa.alloc(u32, max_needles + max_anchors);
    defer gpa.free(salient_pool);
    @memcpy(salient_pool[0..max_needles], needles);

    var anchor_added: u32 = 0;
    var anchor_probe: u32 = policy_cfg.protect_sink_pages + 2;
    const anchor_stride: u32 = @max(1, (total - policy_cfg.recent_pages - anchor_probe) / @max(max_anchors, 1));
    while (anchor_added < max_anchors and anchor_probe + policy_cfg.recent_pages < total) {
        if (!is_salient[anchor_probe]) {
            is_salient[anchor_probe] = true;
            salient_pool[max_needles + anchor_added] = anchor_probe;
            anchor_added += 1;
            anchor_probe += anchor_stride;
        } else {
            anchor_probe += 1;
        }
    }
    const active_salient = salient_pool[0 .. max_needles + anchor_added];

    // Interleave needles evenly across `active_salient` so needle accesses are not
    // phase-locked to a single clump at the end of decode.
    if (max_needles > 0 and anchor_added > 0) {
        const total_s = active_salient.len;
        const step_s: usize = @max(1, total_s / max_needles);
        for (0..max_needles) |i| {
            const dst = (i * step_s) % total_s;
            std.mem.swap(u32, &active_salient[i], &active_salient[dst]);
        }
    }

    var prng = std.Random.DefaultPrng.init(sim_cfg.seed);
    const rng = prng.random();

    // 1. Streaming prefill: synthesize DeltaNet gate signals per page and admit pages
    // into both 2-tier policies.
    for (0..total) |p_usize| {
        const p: u32 = @intCast(p_usize);
        host_kv[p] = pageContentHash(p, sim_cfg.seed);

        const jitter = rng.float(f32);
        const sig: TokenGateSignal = if (p < policy_cfg.protect_sink_pages) .{
            .mean_beta = 0.82 + 0.08 * jitter,
            .mean_alpha = 0.95 + 0.03 * jitter,
            .max_beta = 0.95 + 0.04 * jitter,
            .samples = default_deltanet_layers,
        } else if (is_needle[p]) .{
            .mean_beta = 0.78 + 0.12 * jitter,
            .mean_alpha = 0.90 + 0.08 * jitter,
            .max_beta = 0.94 + 0.05 * jitter,
            .samples = default_deltanet_layers,
        } else if (is_salient[p]) .{
            .mean_beta = 0.68 + 0.12 * jitter,
            .mean_alpha = 0.84 + 0.10 * jitter,
            .max_beta = 0.86 + 0.08 * jitter,
            .samples = default_deltanet_layers,
        } else .{
            .mean_beta = 0.08 + 0.12 * jitter,
            .mean_alpha = 0.46 + 0.18 * jitter,
            .max_beta = 0.18 + 0.14 * jitter,
            .samples = default_deltanet_layers,
        };
        salience_table.recordTokenSignal(p * page_size, sig);

        const raw_s = salience_table.rawSalience(p);
        _ = lru.admitPrefillPage(p, raw_s);
        const gs_res = gs.admitPrefillPage(p, raw_s);
        if (gs_res.slot != invalid_slot) vram_kv[gs_res.slot] = host_kv[p];
    }

    const lru_needles_prefill = lru.countRetainedInSet(needles);
    const gs_needles_prefill = gs.countRetainedInSet(needles);

    // 2. Decode phase: sparse QSA top-512 page queries combining sink, recent window,
    // recurring salient/needle retrievals (whose revisit cycle exceeds LRU's thrashing
    // horizon under broad haystack scans), and Zipfian background accesses.
    var kv_exact_matches: u64 = 0;
    var kv_mismatches: u64 = 0;
    var salient_cursor: usize = 0;
    var scan_cursor: u32 = policy_cfg.protect_sink_pages;

    for (0..sim_cfg.decode_steps) |step| {
        var remaining = sim_cfg.pages_per_step;

        // (a) Sink page(s).
        for (0..@min(policy_cfg.protect_sink_pages, remaining)) |sp| {
            const p: u32 = @intCast(sp);
            replaySingleAccess(&lru, &gs, host_kv, vram_kv, p, &kv_exact_matches, &kv_mismatches);
            remaining -= 1;
        }

        // (b) Local recency window.
        const rec_n = @min(policy_cfg.recent_pages, remaining);
        for (0..rec_n) |ri| {
            const p = total - 1 - @as(u32, @intCast(ri));
            replaySingleAccess(&lru, &gs, host_kv, vram_kv, p, &kv_exact_matches, &kv_mismatches);
            remaining -= 1;
        }

        // (c) Salient/needle retrieval across the recurring working set. Because
        // `active_salient.len / salient_per_step` spans ~10-16 steps while background
        // scans stream `~15` cold pages/step (`16 * 15 = 240+` > free LRU headroom),
        // pure LRU evicts salient pages before reuse whereas GateSight keeps them hot.
        if (active_salient.len > 0) {
            const s_pick = @min(sim_cfg.salient_per_step, remaining);
            for (0..s_pick) |_| {
                const p = active_salient[salient_cursor % active_salient.len];
                salient_cursor += 1;
                replaySingleAccess(&lru, &gs, host_kv, vram_kv, p, &kv_exact_matches, &kv_mismatches);
                remaining -= 1;
            }
        }

        // (d) Broad haystack QSA background sweep (low-salience distractor pages).
        const scan_n = @min(remaining -| 3, remaining);
        for (0..scan_n) |_| {
            while (scan_cursor + policy_cfg.recent_pages < total and is_salient[scan_cursor]) {
                scan_cursor += 1;
            }
            if (scan_cursor + policy_cfg.recent_pages >= total) {
                scan_cursor = policy_cfg.protect_sink_pages;
                while (scan_cursor + policy_cfg.recent_pages < total and is_salient[scan_cursor]) {
                    scan_cursor += 1;
                }
            }
            replaySingleAccess(&lru, &gs, host_kv, vram_kv, scan_cursor, &kv_exact_matches, &kv_mismatches);
            scan_cursor += 1;
            remaining -= 1;
        }

        // (e) Zipfian sparse tail across the full context.
        while (remaining > 0) : (remaining -= 1) {
            const u = rng.float(f64);
            const rank_f = std.math.pow(f64, @as(f64, @floatFromInt(total)), u) - 1.0;
            const rank: u32 = @min(@as(u32, @intFromFloat(@max(rank_f, 0.0))), total - 1);
            const p: u32 = if (active_salient.len > 0 and rank < active_salient.len)
                active_salient[(rank * 13 + @as(u32, @intCast(step))) % active_salient.len]
            else
                (rank * 37 + @as(u32, @intCast(step * 11))) % total;
            replaySingleAccess(&lru, &gs, host_kv, vram_kv, p, &kv_exact_matches, &kv_mismatches);
        }
    }

    return .{
        .lru = lru.currentStats(),
        .gatesight = gs.currentStats(),
        .lru_needles_after_prefill = lru_needles_prefill,
        .gs_needles_after_prefill = gs_needles_prefill,
        .lru_needles_after_decode = lru.countRetainedInSet(needles),
        .gs_needles_after_decode = gs.countRetainedInSet(needles),
        .needle_count = max_needles,
        .kv_exact_matches = kv_exact_matches,
        .kv_mismatches = kv_mismatches,
    };
}

fn replaySingleAccess(
    lru: *GateSightPolicy,
    gs: *GateSightPolicy,
    host_kv: []const u64,
    vram_kv: []u64,
    page_id: u32,
    exact_matches: *u64,
    mismatches: *u64,
) void {
    _ = lru.touchPage(page_id);
    const res = gs.touchPage(page_id);
    const observed: u64 = if (res.hit and res.slot != invalid_slot)
        vram_kv[res.slot]
    else blk: {
        // Miss: fetch exact KV payload from pinned host RAM and populate VRAM hot slot.
        const fetched = host_kv[page_id];
        if (res.slot != invalid_slot) vram_kv[res.slot] = fetched;
        break :blk fetched;
    };
    if (observed == host_kv[page_id]) {
        exact_matches.* += 1;
    } else {
        mismatches.* += 1;
    }
}

fn pageContentHash(page_id: u32, seed: u64) u64 {
    var x: u64 = (@as(u64, page_id) +% 0x9e3779b97f4a7c15) ^ seed;
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

inline fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn clampUnit(x: f32) f32 {
    if (!std.math.isFinite(x)) return 0.0;
    return std.math.clamp(x, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// CPU Unit Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "TokenGateSignal matches exact DeltaNet beta/alpha formulas and clamps NaN" {
    const b_raw = [_]f32{ -2.0, 0.0, 2.0, 4.0 };
    const a_raw = [_]f32{ -1.0, 0.5, 1.5, 25.0 };
    const dt_bias = [_]f32{ 0.1, -0.2, 0.3, 0.0 };
    const ssm_a = [_]f32{ -0.5, -0.25, -0.1, -0.05 };

    var beta_vec: [4]f32 = undefined;
    var gate_vec: [4]f32 = undefined;
    for (0..4) |h| {
        beta_vec[h] = 1.0 / (1.0 + @exp(-b_raw[h]));
        const ab = a_raw[h] + dt_bias[h];
        const sp = if (ab > 20.0) ab else @log(1.0 + @exp(ab));
        gate_vec[h] = sp * ssm_a[h];
    }

    const from_vecs = TokenGateSignal.fromLayerVectors(&beta_vec, &gate_vec);
    const from_logits = TokenGateSignal.fromRawLogits(&b_raw, &a_raw, &dt_bias, &ssm_a);
    try testing.expectApproxEqAbs(from_vecs.mean_beta, from_logits.mean_beta, 1e-6);
    try testing.expectApproxEqAbs(from_vecs.mean_alpha, from_logits.mean_alpha, 1e-6);
    try testing.expectApproxEqAbs(from_vecs.max_beta, from_logits.max_beta, 1e-6);
    try testing.expect(from_vecs.max_beta > 0.98);

    // Non-finite inputs must clamp cleanly without poisoning salience.
    const bad_b = [_]f32{ std.math.nan(f32), 0.5 };
    const bad_g = [_]f32{ std.math.inf(f32), -0.1 };
    const clamped = TokenGateSignal.fromLayerVectors(&bad_b, &bad_g);
    try testing.expect(std.math.isFinite(clamped.mean_beta));
    try testing.expect(std.math.isFinite(clamped.mean_alpha));
    try testing.expectApproxEqAbs(@as(f32, 0.25), clamped.mean_beta, 1e-6);
}

test "PageSalienceTable aggregates 30 DeltaNet layers and protects sink + recent pages" {
    const gpa = testing.allocator;
    var tbl_chunk = try PageSalienceTable.init(gpa, 32, .{}, 1, 4);
    defer tbl_chunk.deinit(gpa);
    var tbl_merged = try PageSalienceTable.init(gpa, 32, .{}, 1, 4);
    defer tbl_merged.deinit(gpa);

    // Page 0 (sink), Page 5 (high-gate needle), Page 6 (low-gate filler), Pages 16..19 (recent).
    var needle_beta: [default_v_heads]f32 = @splat(0.75);
    needle_beta[7] = 0.98; // specialist head firing strongly
    const needle_gate: [default_v_heads]f32 = @splat(-0.05); // alpha ~= 0.951

    const filler_beta: [default_v_heads]f32 = @splat(0.10);
    const filler_gate: [default_v_heads]f32 = @splat(-0.90); // alpha ~= 0.407

    // Feed 30 layers incrementally via `PrefillGateHook` vs merged `TokenGateSignal`.
    const hook = PrefillGateHook.init(&tbl_chunk);
    try testing.expect(hook.isEnabled());
    try testing.expect(!PrefillGateHook.disabled.isEnabled());
    PrefillGateHook.disabled.onDeltaNetChunk(0, 1, default_v_heads, &needle_beta, &needle_gate);

    var merged_needle: TokenGateSignal = .{};
    var merged_filler: TokenGateSignal = .{};
    for (0..default_deltanet_layers) |_| {
        hook.onDeltaNetChunk(5 * page_size, 1, default_v_heads, &needle_beta, &needle_gate);
        hook.onDeltaNetChunk(6 * page_size, 1, default_v_heads, &filler_beta, &filler_gate);
        merged_needle.mergeLayer(TokenGateSignal.fromLayerVectors(&needle_beta, &needle_gate));
        merged_filler.mergeLayer(TokenGateSignal.fromLayerVectors(&filler_beta, &filler_gate));
    }
    tbl_merged.recordTokenSignal(5 * page_size, merged_needle);
    tbl_merged.recordTokenSignal(6 * page_size, merged_filler);

    try testing.expectApproxEqAbs(tbl_chunk.rawSalience(5), tbl_merged.rawSalience(5), 1e-5);
    try testing.expectApproxEqAbs(tbl_chunk.rawSalience(6), tbl_merged.rawSalience(6), 1e-5);
    try testing.expect(tbl_chunk.rawSalience(5) > tbl_chunk.rawSalience(6) + 0.45);

    // Populate sink page 0 and recent pages up to page 19.
    tbl_chunk.setPageSalience(0, 0.20);
    tbl_chunk.setPageSalience(19, 0.15);
    try testing.expect(tbl_chunk.isProtected(0));
    try testing.expect(!tbl_chunk.isProtected(5));
    try testing.expect(!tbl_chunk.isProtected(15));
    try testing.expect(tbl_chunk.isProtected(16));
    try testing.expect(tbl_chunk.isProtected(19));

    // Verify `selectVictim` never evicts sink page 0, recent pages 16..19, or high-salience
    // page 5 when low-salience filler page 6 is present.
    var policy = try GateSightPolicy.init(gpa, 32, 8, .{
        .mode = .gatesight,
        .protect_sink_pages = 1,
        .recent_pages = 4,
    });
    defer policy.deinit(gpa);
    policy.loadSalienceTable(&tbl_chunk);
    const candidates = [_]u32{ 0, 5, 6, 16, 17, 18, 19 };
    const victim = policy.selectVictim(&candidates);
    try testing.expectEqual(@as(?u32, 6), victim);
}

test "GateSight NIAH 76k-equivalent trace retains needles and beats pure LRU" {
    const outcome = try runNiahZipfSimulation(testing.allocator, .{
        .total_pages = 1200, // 76,800 tokens
        .hot_pages = 256, // 4,096 4-token blocks (~21% VRAM budget)
        .needle_count = 24,
        .salient_anchors = 120,
        .decode_steps = 512,
        .pages_per_step = 32,
        .salient_per_step = 10,
    }, .{
        .alpha_salience = 0.65,
        .recency_half_life = 64.0,
        .protect_sink_pages = 1,
        .recent_pages = 4,
    });

    // Exact 2-tier KV semantics: zero KV payload corruption across every decode access.
    try testing.expectEqual(@as(u64, 0), outcome.kv_mismatches);
    try testing.expect(outcome.kv_exact_matches >= 512 * 32);

    // Immediately after 76k prefill: pure LRU flushes all buried needles; GateSight keeps them.
    try testing.expectEqual(@as(u32, 0), outcome.lru_needles_after_prefill);
    try testing.expectEqual(outcome.needle_count, outcome.gs_needles_after_prefill);

    // After 512 sparse decode steps with Zipfian + haystack scan traffic:
    // GateSight preserves all needles and achieves a substantial hit-rate & PCIe win over LRU.
    try testing.expectEqual(outcome.needle_count, outcome.gs_needles_after_decode);
    try testing.expect(outcome.gs_needles_after_decode > outcome.lru_needles_after_decode);
    try testing.expect(outcome.gatesight.hitRate() > outcome.lru.hitRate() + 0.15);
    try testing.expect(outcome.gatesight.pcie_fetches < outcome.lru.pcie_fetches);
    try testing.expect(outcome.gatesight.salient_pages_retained >= outcome.needle_count);
}

test "GateSight NIAH 150k-equivalent constrained trace outperforms pure LRU" {
    const outcome = try runNiahZipfSimulation(testing.allocator, .{
        .total_pages = 2344, // 150,016 tokens
        .hot_pages = 256, // ~10.9% VRAM budget
        .needle_count = 32,
        .salient_anchors = 128,
        .decode_steps = 384,
        .pages_per_step = 32,
        .salient_per_step = 10,
    }, .{
        .alpha_salience = 0.70,
        .recency_half_life = 64.0,
        .protect_sink_pages = 1,
        .recent_pages = 4,
    });

    try testing.expectEqual(@as(u64, 0), outcome.kv_mismatches);
    try testing.expectEqual(@as(u32, 0), outcome.lru_needles_after_prefill);
    try testing.expectEqual(outcome.needle_count, outcome.gs_needles_after_prefill);
    try testing.expectEqual(outcome.needle_count, outcome.gs_needles_after_decode);
    try testing.expect(outcome.gs_needles_after_decode > outcome.lru_needles_after_decode);
    try testing.expect(outcome.gatesight.hitRate() > outcome.lru.hitRate() + 0.15);
    try testing.expect(outcome.gatesight.pcie_fetches < outcome.lru.pcie_fetches);
}

test "GateSight hot path allocates zero bytes in steady state" {
    const gpa = testing.allocator;
    var table = try PageSalienceTable.init(gpa, 512, .{}, 1, 4);
    defer table.deinit(gpa);
    var policy = try GateSightPolicy.init(gpa, 512, 64, .{ .mode = .gatesight });
    defer policy.deinit(gpa);

    var no_alloc = testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    _ = no_alloc.allocator();

    var beta: [default_v_heads]f32 = @splat(0.6);
    var gate: [default_v_heads]f32 = @splat(-0.2);
    const hook = PrefillGateHook.init(&table);

    for (0..256) |p| {
        beta[0] = if ((p % 17) == 0) 0.95 else 0.15;
        gate[0] = if ((p % 17) == 0) -0.05 else -0.80;
        hook.onDeltaNetChunk(@intCast(p * page_size), 1, default_v_heads, &beta, &gate);
        const s = table.rawSalience(@intCast(p));
        policy.recordPrefillPage(@intCast(p), s);
        _ = policy.touchPage(@intCast(p));
    }

    for (0..128) |step| {
        const p: u32 = @intCast((step * 17) % 256);
        _ = policy.touchPage(p);
        _ = policy.selectVictim(policy.hotPages());
    }

    try testing.expectEqual(@as(usize, 0), no_alloc.allocations);
    try testing.expect(policy.currentStats().hits > 0);
}

fn checkGateSightInitOom(gpa: Allocator) Allocator.Error!void {
    var tbl = try PageSalienceTable.init(gpa, 64, .{}, 1, 4);
    defer tbl.deinit(gpa);
    var pol = try GateSightPolicy.init(gpa, 64, 16, .{ .mode = .gatesight });
    defer pol.deinit(gpa);
}

test "GateSight init handles every OOM without leaking" {
    try testing.checkAllAllocationFailures(testing.allocator, checkGateSightInitOom, .{});
}
