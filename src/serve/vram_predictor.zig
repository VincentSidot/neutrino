//! Predictive transition graph, declared workflow rules, and online EWMA
//! Markov auto-learner for `VramArbiter v2` (`#88` Lot 3).
//!
//! All tables are fixed-size stack/struct arrays (`N × N` over `ResourceId`,
//! zero steady-state heap allocations) so lifecycle hooks (`stageStart`,
//! `stageProgress`, `stageDone`) execute in `< 1 us`.

const std = @import("std");

/// Atomic GPU/Pinned-RAM resource managed by `VramArbiter v2`.
pub const ResourceId = enum(u8) {
    llm_moe = 0,
    llm_kv_hot = 1,
    vision_vit = 2,
    audio_stt = 3,
    audio_tts = 4,
    audio_jev = 5,
    image_te = 6,
    image_dit = 7,
    image_vae = 8,
    rag_embed = 9,
    rag_rerank = 10,
    llm_dense = 11,

    /// Total number of atomic resources.
    pub const count: usize = 12;

    /// Stable dotted wire name used in `/v1/vram/*` JSON APIs.
    pub fn asStr(self: ResourceId) []const u8 {
        return switch (self) {
            .llm_moe => "llm.moe",
            .llm_kv_hot => "llm.kv_hot",
            .llm_dense => "llm.dense",
            .vision_vit => "vision.vit",
            .audio_stt => "audio.stt",
            .audio_tts => "audio.tts",
            .audio_jev => "audio.jev",
            .image_te => "image.te",
            .image_dit => "image.dit",
            .image_vae => "image.vae",
            .rag_embed => "rag.embed",
            .rag_rerank => "rag.rerank",
        };
    }

    /// Parses dotted v2 names (`"audio.tts"`, `"image.dit"`, `"rag.embed"`, ...) or legacy v1 names
    /// (`"vision"`, `"stt"`, `"tts"`, `"image_gen"`, `"audio_decide"`).
    pub fn parse(raw: []const u8) ?ResourceId {
        if (std.mem.eql(u8, raw, "llm.moe")) return .llm_moe;
        if (std.mem.eql(u8, raw, "llm.kv_hot")) return .llm_kv_hot;
        if (std.mem.eql(u8, raw, "llm.dense")) return .llm_dense;
        if (std.mem.eql(u8, raw, "vision.vit") or std.mem.eql(u8, raw, "vision")) return .vision_vit;
        if (std.mem.eql(u8, raw, "audio.stt") or std.mem.eql(u8, raw, "stt")) return .audio_stt;
        if (std.mem.eql(u8, raw, "audio.tts") or std.mem.eql(u8, raw, "tts")) return .audio_tts;
        if (std.mem.eql(u8, raw, "audio.jev") or std.mem.eql(u8, raw, "audio_decide")) return .audio_jev;
        if (std.mem.eql(u8, raw, "image.te")) return .image_te;
        if (std.mem.eql(u8, raw, "image.dit") or std.mem.eql(u8, raw, "image_gen")) return .image_dit;
        if (std.mem.eql(u8, raw, "image.vae")) return .image_vae;
        if (std.mem.eql(u8, raw, "rag.embed")) return .rag_embed;
        if (std.mem.eql(u8, raw, "rag.rerank")) return .rag_rerank;
        return null;
    }

    /// True for elastic resources that support partial slab/block resizing.
    pub fn isElastic(self: ResourceId) bool {
        return self == .llm_moe or self == .llm_kv_hot;
    }

    /// True for any core LLM resource (`llm.moe`, `llm.kv_hot`, `llm.dense`).
    pub fn isLlm(self: ResourceId) bool {
        return self == .llm_moe or self == .llm_kv_hot or self == .llm_dense;
    }

    /// True for latency-critical real-time voice resources.
    pub fn isRealTimeAudio(self: ResourceId) bool {
        return self == .audio_stt or self == .audio_tts or self == .audio_jev;
    }
};

/// Lifecycle phase of an atomic resource stage.
pub const StageEvent = enum(u8) {
    start = 0,
    progress = 1,
    done = 2,

    /// Parses `"start"`, `"progress"`, or `"done"`.
    pub fn parse(raw: []const u8) ?StageEvent {
        if (std.mem.eql(u8, raw, "start")) return .start;
        if (std.mem.eql(u8, raw, "progress")) return .progress;
        if (std.mem.eql(u8, raw, "done")) return .done;
        return null;
    }

    /// Canonical lowercase wire string.
    pub fn asStr(self: StageEvent) []const u8 {
        return @tagName(self);
    }
};

/// Action emitted by the predictor / workflow graph for `VramArbiter` to execute.
pub const ActionKind = enum(u8) {
    preload,
    offload,
    regrow_moe,

    /// Parses `"preload"`, `"offload"`, or `"regrow_moe"`.
    pub fn parse(raw: []const u8) ?ActionKind {
        if (std.mem.eql(u8, raw, "preload")) return .preload;
        if (std.mem.eql(u8, raw, "offload")) return .offload;
        if (std.mem.eql(u8, raw, "regrow_moe")) return .regrow_moe;
        return null;
    }

    /// Canonical lowercase wire string.
    pub fn asStr(self: ActionKind) []const u8 {
        return @tagName(self);
    }
};

/// A single recommended background DMA or residency action.
pub const Action = struct {
    kind: ActionKind,
    target: ResourceId,
    confidence: f32,
};

/// Explicit workflow rule declared by an application (`POST /v1/vram/workflows`)
/// or built-in preset (e.g. `stageProgress(image.dit, 0.7) -> preload(image.vae)`).
pub const WorkflowRule = struct {
    trigger_res: ResourceId,
    trigger_event: StageEvent,
    /// Minimum progress fraction in `[0.0, 1.0]` for `.progress` rules (ignored otherwise).
    min_progress: f32 = 0.0,
    action: ActionKind,
    target_res: ResourceId,
    /// Prior transition weight in `(0.0, 1.0]` used to seed the Markov edge.
    prior: f32 = 0.85,
};

/// Runtime PCIe Gen3 (`12.7 GB/s`) congestion context passed to `recommend`.
pub const BusContext = struct {
    /// True while real-time STT/TTS/Jev DMA is active on the bus.
    audio_active: bool = false,
    /// Current `llm.moe` slab hit rate (`< 0.96` indicates heavy PCIe MoE miss traffic).
    moe_hit_rate: f64 = 1.0,
    /// Estimated DMA reload time in milliseconds per resource.
    dma_ms: [ResourceId.count]f32 = @splat(40.0),
};

/// Maximum number of explicit workflow rules stored without heap allocations.
pub const max_workflow_rules: usize = 32;
/// Maximum actions returned by a single stage event.
pub const max_actions_per_event: usize = 8;

/// Fixed-capacity action list returned by `Predictor.onStageEvent`.
pub const ActionList = struct {
    items: [max_actions_per_event]Action = undefined,
    len: usize = 0,

    /// Returns the populated action slice.
    pub fn slice(self: *const ActionList) []const Action {
        return self.items[0..self.len];
    }

    fn pushUnique(self: *ActionList, act: Action) void {
        for (self.items[0..self.len]) |*existing| {
            if (existing.kind == act.kind and existing.target == act.target) {
                if (act.confidence > existing.confidence) existing.confidence = act.confidence;
                return;
            }
        }
        if (self.len < max_actions_per_event) {
            self.items[self.len] = act;
            self.len += 1;
        }
    }
};

/// Per-edge online Markov & prefetch efficiency state.
const EdgeStats = struct {
    /// Decayed observation weight for transition `src -> dst`.
    weight: f32 = 0.0,
    /// EWMA inter-arrival time in milliseconds between `src` and `dst`.
    ewma_dt_ms: f32 = 0.0,
    /// Number of observed transitions.
    observations: u32 = 0,
    /// Prefetches triggered by this edge that were actually consumed before eviction.
    prefetch_hits: u32 = 0,
    /// Prefetches triggered by this edge that went unused or were contradicted.
    prefetch_wasted: u32 = 0,
    /// Attenuation multiplier in `(0.1, 1.0]` lowered automatically when waste ratio is high.
    attenuation: f32 = 1.0,
};

const PendingPrefetch = struct {
    active: bool = false,
    src: ResourceId = .llm_moe,
    issued_ms: i64 = 0,
};

/// Online EWMA Markov transition predictor + declarative workflow rule engine.
pub const Predictor = struct {
    const n_res = ResourceId.count;

    /// EWMA decay factor applied to outgoing edges on every transition out of `src`.
    decay: f32 = 0.85,
    /// Minimum effective probability required to emit a speculative preload.
    prefetch_prob_thresh: f32 = 0.55,
    /// Maximum ratio `ewma_dt_ms / max(dma_ms, 5)` above which prefetching is too early.
    max_lead_ratio: f32 = 25.0,
    /// Hard upper bound on `ewma_dt_ms` (ms) for speculative prefetching.
    max_lead_ms: f32 = 4_000.0,
    /// Waste ratio above which an edge's attenuation is cut (`prefetch_wasted / total`).
    waste_attenuate_thresh: f32 = 0.40,
    /// Minimum MoE hit rate required to allow non-audio background prefetches over PCIe Gen3.
    min_moe_hit_rate_for_bg: f64 = 0.96,

    edges: [n_res][n_res]EdgeStats = @splat(@splat(.{})),
    row_total: [n_res]f32 = @splat(0.0),

    last_res: ?ResourceId = null,
    last_event_ms: i64 = 0,
    /// Tracks which `.progress` rules already fired during the current stage run.
    rule_fired_in_stage: [max_workflow_rules]bool = @splat(false),
    /// Tracks in-flight speculative prefetches per target resource for hit/waste accounting.
    pending_prefetch: [n_res]PendingPrefetch = @splat(.{}),

    rules: [max_workflow_rules]WorkflowRule = undefined,
    rule_count: usize = 0,

    /// Aggregate counters across all edges.
    total_prefetch_hits: u64 = 0,
    total_prefetch_wasted: u64 = 0,

    /// Creates a clean zero-prior predictor (pure online auto-learning).
    pub fn init() Predictor {
        return .{};
    }

    /// Removes all declared workflow rules (retaining learned online edges unless `reset_learning`).
    pub fn clearWorkflows(self: *Predictor, reset_learning: bool) void {
        self.rule_count = 0;
        self.rule_fired_in_stage = @splat(false);
        if (reset_learning) {
            self.edges = @splat(@splat(.{}));
            self.row_total = @splat(0.0);
            self.last_res = null;
            self.pending_prefetch = @splat(.{});
        }
    }

    /// Adds a declarative workflow rule and seeds a modest prior on its Markov edge
    /// when `rule.action == .preload`. Returns `false` if `max_workflow_rules` is reached.
    pub fn addRule(self: *Predictor, rule: WorkflowRule) bool {
        if (self.rule_count >= max_workflow_rules) return false;
        self.rules[self.rule_count] = rule;
        self.rule_fired_in_stage[self.rule_count] = false;
        self.rule_count += 1;
        if (rule.action == .preload and rule.prior > 0.0) {
            const si = @backingInt(rule.trigger_res);
            const di = @backingInt(rule.target_res);
            if (si != di) {
                const seed = std.math.clamp(rule.prior, 0.05, 1.0) * 2.0;
                self.edges[si][di].weight += seed;
                self.row_total[si] += seed;
                if (self.edges[si][di].ewma_dt_ms == 0.0) {
                    self.edges[si][di].ewma_dt_ms = 120.0;
                }
            }
        }
        return true;
    }

    /// Installs one of the built-in named workflow presets (`"voice"`, `"image"`, `"vision"`).
    pub fn applyPresetWorkflow(self: *Predictor, name: []const u8) bool {
        if (std.mem.eql(u8, name, "voice") or std.mem.eql(u8, name, "squawk")) {
            _ = self.addRule(.{ .trigger_res = .audio_jev, .trigger_event = .start, .action = .preload, .target_res = .audio_stt, .prior = 0.85 });
            _ = self.addRule(.{ .trigger_res = .audio_stt, .trigger_event = .done, .action = .preload, .target_res = .audio_tts, .prior = 0.90 });
            _ = self.addRule(.{ .trigger_res = .llm_moe, .trigger_event = .start, .action = .preload, .target_res = .audio_tts, .prior = 0.90 });
            _ = self.addRule(.{ .trigger_res = .audio_tts, .trigger_event = .done, .action = .preload, .target_res = .audio_jev, .prior = 0.85 });
            return true;
        }
        if (std.mem.eql(u8, name, "image")) {
            _ = self.addRule(.{ .trigger_res = .image_te, .trigger_event = .start, .action = .preload, .target_res = .image_dit, .prior = 0.95 });
            _ = self.addRule(.{ .trigger_res = .image_te, .trigger_event = .done, .action = .offload, .target_res = .image_te, .prior = 1.0 });
            _ = self.addRule(.{ .trigger_res = .image_dit, .trigger_event = .progress, .min_progress = 0.70, .action = .preload, .target_res = .image_vae, .prior = 0.95 });
            _ = self.addRule(.{ .trigger_res = .image_dit, .trigger_event = .done, .action = .offload, .target_res = .image_dit, .prior = 1.0 });
            _ = self.addRule(.{ .trigger_res = .image_dit, .trigger_event = .done, .action = .regrow_moe, .target_res = .llm_moe, .prior = 0.85 });
            _ = self.addRule(.{ .trigger_res = .image_vae, .trigger_event = .done, .action = .offload, .target_res = .image_vae, .prior = 1.0 });
            return true;
        }
        if (std.mem.eql(u8, name, "vision")) {
            _ = self.addRule(.{ .trigger_res = .vision_vit, .trigger_event = .done, .action = .offload, .target_res = .vision_vit, .prior = 1.0 });
            _ = self.addRule(.{ .trigger_res = .vision_vit, .trigger_event = .done, .action = .regrow_moe, .target_res = .llm_moe, .prior = 0.95 });
            return true;
        }
        return false;
    }

    /// Returns the current effective transition probability `P(src -> dst)` in `[0, 1]`.
    pub fn transitionProb(self: *const Predictor, src: ResourceId, dst: ResourceId) f32 {
        const si = @backingInt(src);
        const di = @backingInt(dst);
        const denom = self.row_total[si];
        if (denom <= 0.0) return 0.0;
        const e = self.edges[si][di];
        return std.math.clamp((e.weight / denom) * e.attenuation, 0.0, 1.0);
    }

    /// Returns the EWMA inter-arrival latency in milliseconds for `src -> dst`.
    pub fn expectedLeadMs(self: *const Predictor, src: ResourceId, dst: ResourceId) f32 {
        return self.edges[@backingInt(src)][@backingInt(dst)].ewma_dt_ms;
    }

    /// Marks `target` as having had a speculative preload triggered from `src`.
    pub fn recordPrefetchIssued(self: *Predictor, src: ResourceId, target: ResourceId, now_ms: i64) void {
        self.pending_prefetch[@backingInt(target)] = .{
            .active = true,
            .src = src,
            .issued_ms = now_ms,
        };
    }

    /// Records that a previously prefetched `target` was evicted or cancelled unused,
    /// attenuating the triggering edge so noisy predictions self-dampen.
    pub fn recordPrefetchWasted(self: *Predictor, target: ResourceId) void {
        const ti = @backingInt(target);
        const p = &self.pending_prefetch[ti];
        if (!p.active) return;
        const si = @backingInt(p.src);
        p.active = false;
        const e = &self.edges[si][ti];
        e.prefetch_wasted += 1;
        self.total_prefetch_wasted += 1;
        self.updateAttenuation(e);
    }

    /// Records an atomic stage lifecycle event (`start`, `progress`, `done`), updates
    /// the online EWMA Markov matrix, credits prefetch hits, and returns recommended
    /// background actions gated by PCIe Gen3 congestion and `dt_ms` lead windows.
    pub fn onStageEvent(
        self: *Predictor,
        res: ResourceId,
        ev: StageEvent,
        progress: f32,
        now_ms: i64,
        bus: BusContext,
    ) ActionList {
        var actions: ActionList = .{};
        const ri = @backingInt(res);

        if (ev == .start) {
            // Reset one-shot `.progress` rule flags for this resource.
            for (0..self.rule_count) |i| {
                if (self.rules[i].trigger_res == res) self.rule_fired_in_stage[i] = false;
            }

            // Credit speculative prefetch hit if `res` was preloaded ahead of time.
            if (self.pending_prefetch[ri].active) {
                const src_i = @backingInt(self.pending_prefetch[ri].src);
                self.pending_prefetch[ri].active = false;
                const pe = &self.edges[src_i][ri];
                pe.prefetch_hits += 1;
                self.total_prefetch_hits += 1;
                self.updateAttenuation(pe);
            }

            // Any *other* pending prefetch triggered by `last_res` that was not chosen
            // is contradicted when a different resource starts.
            if (self.last_res) |prev| {
                const pi = @backingInt(prev);
                for (0..n_res) |ti| {
                    if (ti != ri and self.pending_prefetch[ti].active and @backingInt(self.pending_prefetch[ti].src) == pi) {
                        self.recordPrefetchWasted(@fromBackingInt(@intCast(ti)));
                    }
                }
                if (prev != res) {
                    const dt_i = @max(@as(i64, 1), now_ms - self.last_event_ms);
                    const dt_f: f32 = @floatFromInt(@min(dt_i, 60_000));
                    self.observeTransition(prev, res, dt_f);
                }
            }
            self.last_res = res;
            self.last_event_ms = now_ms;
        } else if (ev == .done) {
            self.last_res = res;
            self.last_event_ms = now_ms;
        }

        // 1. Evaluate declared workflow rules first.
        const bus_congested = bus.audio_active or (bus.moe_hit_rate < self.min_moe_hit_rate_for_bg);
        for (0..self.rule_count) |i| {
            const rule = self.rules[i];
            if (rule.trigger_res != res or rule.trigger_event != ev) continue;
            if (ev == .progress) {
                if (progress < rule.min_progress or self.rule_fired_in_stage[i]) continue;
                self.rule_fired_in_stage[i] = true;
            }
            if (rule.action == .preload and bus_congested and !rule.target_res.isRealTimeAudio()) continue;
            actions.pushUnique(.{
                .kind = rule.action,
                .target = rule.target_res,
                .confidence = rule.prior,
            });
        }

        // 2. Evaluate online-learned Markov edges (on `.start` and `.done`).
        if (ev == .start or ev == .done) {
            for (0..n_res) |di| {
                if (di == ri) continue;
                const dst: ResourceId = @fromBackingInt(@intCast(di));
                const e = self.edges[ri][di];
                if (e.observations == 0 and e.weight <= 0.0) continue;
                const prob = self.transitionProb(res, dst);
                if (prob < self.prefetch_prob_thresh) continue;

                // Gate by lead time: don't prefetch if `dst` typically arrives much later
                // than its DMA cost (would waste VRAM while idle).
                const dma = @max(bus.dma_ms[di], 5.0);
                const max_dt = @min(self.max_lead_ms, dma * self.max_lead_ratio);
                if (e.ewma_dt_ms > max_dt) continue;

                // PCIe Gen3 anti-thrashing guard: never let background non-audio DMA
                // compete with active real-time audio or heavy MoE miss traffic.
                if (bus_congested and !dst.isRealTimeAudio()) continue;

                actions.pushUnique(.{
                    .kind = .preload,
                    .target = dst,
                    .confidence = prob,
                });
            }
        }

        return actions;
    }

    fn observeTransition(self: *Predictor, src: ResourceId, dst: ResourceId, dt_ms: f32) void {
        const si = @backingInt(src);
        const di = @backingInt(dst);

        var new_total: f32 = 0.0;
        for (0..n_res) |j| {
            self.edges[si][j].weight *= self.decay;
            new_total += self.edges[si][j].weight;
        }
        self.edges[si][di].weight += 1.0;
        self.row_total[si] = new_total + 1.0;

        const e = &self.edges[si][di];
        if (e.observations == 0 and e.ewma_dt_ms == 0.0) {
            e.ewma_dt_ms = dt_ms;
        } else {
            e.ewma_dt_ms = 0.7 * e.ewma_dt_ms + 0.3 * dt_ms;
        }
        e.observations += 1;
    }

    fn updateAttenuation(self: *Predictor, e: *EdgeStats) void {
        const total = e.prefetch_hits + e.prefetch_wasted;
        if (total < 3) return;
        const waste_ratio = @as(f32, @floatFromInt(e.prefetch_wasted)) / @as(f32, @floatFromInt(total));
        if (waste_ratio > self.waste_attenuate_thresh) {
            e.attenuation = @max(0.15, e.attenuation * 0.65);
        } else if (waste_ratio < 0.15) {
            e.attenuation = @min(1.0, e.attenuation + 0.10);
        }
    }
};

test "Predictor learns repeating A -> B -> C with zero declared workflows" {
    var pred = Predictor.init();
    const bus: BusContext = .{};
    var now: i64 = 1_000;

    // Repeat `audio.jev -> audio.stt -> audio.tts` 4 times with 60 ms inter-arrival.
    for (0..4) |_| {
        _ = pred.onStageEvent(.audio_jev, .start, 0, now, bus);
        now += 60;
        _ = pred.onStageEvent(.audio_stt, .start, 0, now, bus);
        now += 60;
        _ = pred.onStageEvent(.audio_tts, .start, 0, now, bus);
        now += 500;
    }

    try std.testing.expect(pred.transitionProb(.audio_jev, .audio_stt) > 0.75);
    try std.testing.expect(pred.transitionProb(.audio_stt, .audio_tts) > 0.75);

    const acts = pred.onStageEvent(.audio_jev, .start, 0, now, bus);
    var predicted_stt = false;
    for (acts.slice()) |a| {
        if (a.kind == .preload and a.target == .audio_stt) predicted_stt = true;
    }
    try std.testing.expect(predicted_stt);
}

test "Predictor skips prefetches on long inter-arrival latency and attenuates wasted edges" {
    var pred = Predictor.init();
    const bus: BusContext = .{};
    var now: i64 = 1_000;

    // Very slow transition (20 s apart): should NOT recommend speculative preload.
    for (0..4) |_| {
        _ = pred.onStageEvent(.vision_vit, .start, 0, now, bus);
        now += 20_000;
        _ = pred.onStageEvent(.image_te, .start, 0, now, bus);
        now += 20_000;
    }
    const slow_acts = pred.onStageEvent(.vision_vit, .start, 0, now, bus);
    try std.testing.expectEqual(@as(usize, 0), slow_acts.slice().len);

    // Fast transition that keeps getting contradicted should auto-attenuate below threshold.
    var p2 = Predictor.init();
    _ = p2.addRule(.{ .trigger_res = .image_te, .trigger_event = .start, .action = .preload, .target_res = .image_dit, .prior = 0.80 });
    for (0..6) |_| {
        p2.recordPrefetchIssued(.image_te, .image_dit, 100);
        p2.recordPrefetchWasted(.image_dit);
    }
    try std.testing.expect(p2.transitionProb(.image_te, .image_dit) < p2.prefetch_prob_thresh);
}

test "Predictor enforces PCIe Gen3 congestion guard and workflow stage triggers" {
    var pred = Predictor.init();
    try std.testing.expect(pred.applyPresetWorkflow("image"));

    // Progress below 0.70 should not trigger image.vae preload yet.
    const a_early = pred.onStageEvent(.image_dit, .progress, 0.50, 1_000, .{});
    try std.testing.expectEqual(@as(usize, 0), a_early.slice().len);

    // At 0.75 with idle bus -> preload image.vae (once).
    const a_mid = pred.onStageEvent(.image_dit, .progress, 0.75, 1_100, .{});
    try std.testing.expectEqual(@as(usize, 1), a_mid.slice().len);
    try std.testing.expectEqual(ActionKind.preload, a_mid.slice()[0].kind);
    try std.testing.expectEqual(ResourceId.image_vae, a_mid.slice()[0].target);

    // Duplicate progress tick in same stage does not re-emit.
    const a_dup = pred.onStageEvent(.image_dit, .progress, 0.85, 1_200, .{});
    try std.testing.expectEqual(@as(usize, 0), a_dup.slice().len);

    // Under heavy MoE miss traffic (hit_rate = 0.90), non-audio preload is suppressed.
    const a_busy = pred.onStageEvent(.image_te, .start, 0.0, 2_000, .{ .moe_hit_rate = 0.90 });
    try std.testing.expectEqual(@as(usize, 0), a_busy.slice().len);

    // When image.dit finishes -> offload image.dit AND regrow llm.moe.
    const a_done = pred.onStageEvent(.image_dit, .done, 1.0, 2_500, .{});
    var saw_offload = false;
    var saw_regrow = false;
    for (a_done.slice()) |a| {
        if (a.kind == .offload and a.target == .image_dit) saw_offload = true;
        if (a.kind == .regrow_moe and a.target == .llm_moe) saw_regrow = true;
    }
    try std.testing.expect(saw_offload and saw_regrow);
}
