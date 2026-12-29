//! Shared single-slot serving drivers, sampler/metrics vtable bridges, OpenAI tool
//! argument helpers, and `SingleSlotBase` runtime state reused by `NemoChonkBackend`
//! and `GlimmerBackend` (`#162`).

const std = @import("std");
const log = std.log.scoped(.serve_drivers);
const cuda = @import("cuda");
const dflash = @import("dflash");
const common = @import("common.zig");
const decode_policy = @import("decode_policy.zig");
const metrics = @import("metrics.zig");
const progress = @import("progress.zig");
const llm_backend = @import("llm_backend.zig");
const loop_detector = @import("loop_detector.zig");
const vram_arbiter = @import("vram_arbiter.zig");

const Allocator = std.mem.Allocator;

/// Forwards prefill/decode progress callbacks into lock-free `MetricsStore` (`#134`, `#162`).
pub const LiveMetricsBridge = struct {
    ms: ?*metrics.MetricsStore,
    io: std.Io,

    /// Returns a canonical `ProgressHook` vtable pointing to `self`.
    pub fn asHook(self: *LiveMetricsBridge) dflash.serve_hooks.ProgressHook {
        return .{
            .ctx = self,
            .onPrefillStartFn = onPrefillStart,
            .onPrefillChunkFn = onPrefillChunk,
            .onDecodeStartFn = onDecodeStart,
            .onDecodeTokenFn = onDecodeToken,
        };
    }

    fn onPrefillStart(ctx: *anyopaque, total_new: u32, cached: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.beginPrefill(total_new, cached, metrics.nowMs(s.io));
    }

    fn onPrefillChunk(ctx: *anyopaque, done: u32, _: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.updatePrefill(done, metrics.nowMs(s.io));
    }

    fn onDecodeStart(ctx: *anyopaque) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.beginDecode(metrics.nowMs(s.io));
    }

    fn onDecodeToken(ctx: *anyopaque, generated: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.updateDecode(generated, metrics.nowMs(s.io));
    }
};

/// Generic `SampleHook` bridge forwarding backend sampling, Leviathan verification,
/// and dynamic logit masks to shared `DecodePolicy` (`#130`, `#152`, `#162`).
pub fn GenericSamplerBridge(comptime TokType: type, comptime Traits: type) type {
    return struct {
        policy: decode_policy.DecodePolicy,
        tok: *const TokType,
        last_entropy: ?f32 = null,

        const Self = @This();

        /// Returns a canonical `SampleHook` vtable pointing to `self`.
        pub fn asHook(self: *Self) dflash.serve_hooks.SampleHook {
            return .{
                .ctx = self,
                .sampleFn = sampleFn,
                .sampleTopKFn = if (Traits.supports_topk) sampleTopKFn else null,
                .sampleDraftTopKFn = if (Traits.supports_topk) sampleDraftTopKFn else null,
                .verifyDraftTopKFn = if (Traits.supports_topk) verifyDraftTopKFn else null,
                .verifyDraftFullFn = verifyDraftFullFn,
                .needsHostLogitsFn = needsHostLogitsFn,
                .blocksTop1Fn = blocksTop1Fn,
                .blocksSpeculationFn = blocksSpeculationFn,
                .allowsTokenFn = allowsTokenFn,
                .specBeginFn = specBeginFn,
                .specAdvanceFn = specAdvanceFn,
                .specEndFn = specEndFn,
                .forcedTokensFn = if (comptime @hasDecl(Traits, "encodeForced")) forcedTokensFn else null,
                .triggersBoundaryFn = triggersBoundaryFn,
                .onCommittedFn = onCommittedFn,
                .pieceFn = if (Traits.supports_piece) pieceFn else null,
            };
        }

        fn castSelf(ctx: *anyopaque) *Self {
            return @ptrCast(@alignCast(ctx));
        }

        fn sampleDraftTopKFn(ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize) dflash.DraftDist {
            return castSelf(ctx).policy.sampleDraftTopK(ids, vals, pos);
        }

        fn verifyDraftTopKFn(
            ctx: *anyopaque,
            draft: *const dflash.DraftDist,
            ids: []const u32,
            vals: []const f32,
            pos: usize,
            in_thinking: bool,
        ) ?dflash.serve_hooks.VerifyOutcome {
            const s = castSelf(ctx);
            const r = s.policy.verifyDraftDistTopK(draft, ids, vals, pos, Traits.vocabView(s.tok), in_thinking) orelse return null;
            if (std.math.isFinite(r.entropy)) s.last_entropy = r.entropy;
            return .{ .accepted = r.accepted, .token = r.token, .entropy = r.entropy };
        }

        fn verifyDraftFullFn(
            ctx: *anyopaque,
            draft: *const dflash.DraftDist,
            logits: []f32,
            pos: usize,
            in_thinking: bool,
        ) dflash.serve_hooks.VerifyOutcome {
            const s = castSelf(ctx);
            const r = s.policy.verifyDraftDistLogits(draft, logits, pos, Traits.vocabView(s.tok), in_thinking);
            if (std.math.isFinite(r.entropy)) s.last_entropy = r.entropy;
            return .{ .accepted = r.accepted, .token = r.token, .entropy = r.entropy };
        }

        fn sampleTopKFn(ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?dflash.serve_hooks.SampleOutcome {
            const s = castSelf(ctx);
            const r = s.policy.sampleTopK(ids, vals, pos, Traits.vocabView(s.tok), in_thinking) orelse return null;
            if (std.math.isFinite(r.entropy)) s.last_entropy = r.entropy;
            return .{ .token = r.token, .entropy = r.entropy };
        }

        fn sampleFn(ctx: *anyopaque, logits: []f32, pos: usize, in_thinking: bool) dflash.serve_hooks.SampleOutcome {
            const s = castSelf(ctx);
            const r = s.policy.sampleLogits(logits, pos, Traits.vocabView(s.tok), in_thinking);
            if (std.math.isFinite(r.entropy)) s.last_entropy = r.entropy;
            return .{ .token = r.token, .entropy = r.entropy };
        }

        fn needsHostLogitsFn(ctx: *anyopaque, in_thinking: bool) bool {
            return castSelf(ctx).policy.needsHostLogits(in_thinking);
        }

        fn blocksTop1Fn(ctx: *anyopaque, top1_tok: u32, in_thinking: bool) bool {
            const s = castSelf(ctx);
            return s.policy.blocksTop1(top1_tok, Traits.vocabView(s.tok), in_thinking);
        }

        fn blocksSpeculationFn(ctx: *anyopaque, in_thinking: bool) bool {
            return castSelf(ctx).policy.blocksSpeculation(in_thinking);
        }

        fn allowsTokenFn(ctx: *anyopaque, tok_id: u32, in_thinking: bool) bool {
            const s = castSelf(ctx);
            return s.policy.allowsToken(tok_id, Traits.vocabView(s.tok), in_thinking);
        }

        fn specBeginFn(ctx: *anyopaque) void {
            castSelf(ctx).policy.specBegin();
        }

        fn specAdvanceFn(ctx: *anyopaque, tok_id: u32, was_in_thinking: bool) void {
            const s = castSelf(ctx);
            s.policy.specAdvance(tok_id, Traits.vocabView(s.tok), was_in_thinking);
        }

        fn specEndFn(ctx: *anyopaque) void {
            castSelf(ctx).policy.specEnd();
        }

        fn forcedTokensFn(ctx: *anyopaque, in_thinking: bool, out: []u32) usize {
            const s = castSelf(ctx);
            if (out.len == 0) return 0;
            var byte_buf: [64]u8 = undefined;
            const n_bytes = s.policy.forcedBytes(in_thinking, &byte_buf);
            if (n_bytes == 0) return 0;
            const n_toks = Traits.encodeForced(s.tok, byte_buf[0..n_bytes], out);
            if (n_toks == 0) return 0;
            const vocab = Traits.vocabView(s.tok);
            s.policy.specBegin();
            defer s.policy.specEnd();
            var valid: usize = 0;
            for (out[0..n_toks]) |tid| {
                if (!s.policy.allowsToken(tid, vocab, in_thinking)) break;
                s.policy.specAdvance(tid, vocab, in_thinking);
                valid += 1;
            }
            return valid;
        }

        fn triggersBoundaryFn(ctx: *anyopaque, tok_id: u32, prev_t: bool, next_t: bool) bool {
            return castSelf(ctx).policy.triggersMtpBoundary(tok_id, prev_t, next_t);
        }

        fn onCommittedFn(ctx: *anyopaque, tok_id: u32, in_thinking: bool) void {
            const s = castSelf(ctx);
            s.policy.onCommitted(tok_id, Traits.piece(s.tok, tok_id), in_thinking);
        }

        fn pieceFn(ctx: *anyopaque, tok_id: u32) []const u8 {
            return Traits.piece(castSelf(ctx).tok, tok_id);
        }
    };
}

/// Checks stop-sequence match and repetition-loop detector after emitting `tid`,
/// returning `.stop` when generation should terminate early (`#162`).
pub fn postTokenCheck(
    stop_matched: bool,
    loop_det: *loop_detector.LoopDetector,
    loop_hit: *?loop_detector.LoopMetrics,
    last_entropy: ?*?f32,
    tid: u32,
) dflash.serve_hooks.TokenAction {
    if (stop_matched) return .stop;
    const step_ent: ?f32 = if (last_entropy) |ep| blk: {
        const v = ep.*;
        ep.* = null;
        break :blk v;
    } else null;
    if (loop_det.push(tid, step_ent)) |lm| {
        loop_hit.* = lm;
        return .stop;
    }
    return .cont;
}

/// Stringifies an OpenAI JSON tool-call `arguments` value (`string`, `null`, or object) inside `ra`.
pub fn stringifyToolCallArgs(ra: Allocator, args_opt: ?std.json.Value) Allocator.Error![]const u8 {
    const av = args_opt orelse return "{}";
    return switch (av) {
        .string => |s| s,
        .null => "{}",
        else => try std.json.Stringify.valueAlloc(ra, av, .{}),
    };
}

/// Resolves the canonical OpenAI `StopReason` from loop/cancel/stop-seq/length flags (`#162`).
pub fn resolveStopReason(
    loop_hit: ?common.LoopMetrics,
    cancelled: bool,
    stopped_by_seq: bool,
    hit_length: bool,
) common.StopReason {
    if (loop_hit != null) return .repetition_loop;
    if (cancelled) return .cancelled;
    if (stopped_by_seq) return .stop_sequence;
    if (hit_length) return .max_tokens;
    return .eos;
}

/// Opens a new CUDA context on device 0 or binds an existing daemon-owned `external_context`.
pub fn acquireCudaContext(external_context: ?cuda.Context) cuda.Error!struct { ctx: cuda.Context, owns: bool } {
    if (external_context) |ext| {
        try ext.setCurrent();
        return .{ .ctx = ext, .owns = false };
    }
    try cuda.init();
    const dev = try cuda.Device.get(0);
    return .{ .ctx = try cuda.Context.create(dev, .{}), .owns = true };
}

/// Shared single-slot backend runtime plumbing (CUDA context, `VramArbiter`, mutexes,
/// cached VRAM/TPS telemetry, and request/cancel atomics) embedded in `NemoChonkBackend`
/// and `GlimmerBackend` (`#162`).
pub const SingleSlotBase = struct {
    gpa: Allocator,
    io: std.Io,
    context: cuda.Context,
    owns_context: bool = true,
    arbiter: vram_arbiter.VramArbiter,
    ext_arbiter: ?*vram_arbiter.VramArbiter = null,
    model_name: []u8,
    vram_ceiling_mib: u64,
    auto_vram: bool,
    prev_mem_info: ?vram_arbiter.MemInfoHook = null,
    has_attached_mem_info: bool = false,
    engine_mu: std.Io.Mutex = .init,
    stats_mu: std.Io.Mutex = .init,
    cached_kv_used: u64 = 0,
    cached_vram_used_mib: u64 = 0,
    cached_vram_total_mib: u64 = 0,
    last_decode_tps: f64 = 0.0,
    last_prefill_tps: f64 = 0.0,
    active_requests: std.atomic.Value(u32) = .init(0),
    queued_requests: std.atomic.Value(u32) = .init(0),
    cancel_requested: std.atomic.Value(bool) = .init(false),
    /// FIFO waiter queue guarding single-slot engine contention with live `queued` positions (`#188`).
    queue_mu: std.Io.Mutex = .init,
    queue_cond: std.Io.Condition = .init,
    next_ticket: u64 = 1,
    waiters: [64]u64 = @splat(0),
    waiter_len: usize = 0,
    slot_busy: bool = false,

    /// Initializes the shared base state and configures the local `VramArbiter` when unattached.
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        ctx: cuda.Context,
        owns_context: bool,
        model_name: []u8,
        vram_ceiling_mib: u64,
        vram_max_mib: u64,
        auto_vram: bool,
        ext_arbiter: ?*vram_arbiter.VramArbiter,
    ) SingleSlotBase {
        var arbiter = vram_arbiter.VramArbiter.init(io, vram_ceiling_mib);
        if (ext_arbiter == null) {
            arbiter.configureAutoVram(auto_vram, vram_ceiling_mib, vram_max_mib, 512, 2_000);
        }
        return .{
            .gpa = gpa,
            .io = io,
            .context = ctx,
            .owns_context = owns_context,
            .arbiter = arbiter,
            .ext_arbiter = ext_arbiter,
            .model_name = model_name,
            .vram_ceiling_mib = vram_ceiling_mib,
            .auto_vram = auto_vram,
        };
    }

    /// Returns the active `VramArbiter` (daemon-shared if attached, else local).
    pub fn activeArbiter(self: *SingleSlotBase) *vram_arbiter.VramArbiter {
        return self.ext_arbiter orelse &self.arbiter;
    }

    /// Returns the live runtime VRAM ceiling in MiB from the active `VramArbiter` (`#191`).
    pub fn liveCeilingMib(self: *SingleSlotBase) u64 {
        return self.activeArbiter().livePolicyBounds().ceiling_mib;
    }

    /// Returns the live runtime `auto_vram` flag from the active `VramArbiter` (`#191`).
    pub fn liveAutoVram(self: *SingleSlotBase) bool {
        return self.activeArbiter().livePolicyBounds().auto_vram;
    }

    /// Registers an ephemeral `0 MiB`-at-rest `.vision` engine with the active `VramArbiter`.
    pub fn registerEphemeralVision(self: *SingleSlotBase, typical_vram_bytes: u64) void {
        self.activeArbiter().register(.vision, .{
            .initial_state = .cold,
            .mode = .ephemeral,
            .pinned_bytes = 0,
            .typical_vram_bytes = typical_vram_bytes,
            .idle_ttl_ms = 0,
        });
    }

    /// Binds `queryCardMemHook` to the active `VramArbiter` so telemetry reads this CUDA context (`#190`).
    /// Saves any prior daemon hook so `detachArbiterHooks` restores it cleanly without losing context binding.
    pub fn attachMemInfoHook(self: *SingleSlotBase) void {
        self.prev_mem_info = self.activeArbiter().swapMemInfoHook(.{
            .ctx = self,
            .queryFn = queryCardMemHook,
        });
        self.has_attached_mem_info = true;
    }

    /// Restores prior `VramArbiter` hooks and clears `.vision` before freeing the owning backend (`#174`, `#190`).
    pub fn detachArbiterHooks(self: *SingleSlotBase, clear_elastic: bool) void {
        const arb = self.activeArbiter();
        if (clear_elastic) arb.setElasticHook(null);
        arb.setKvElasticHook(null);
        arb.setLlmFootprintHook(null);
        arb.unregister(.vision);
        arb.setModelState(null, null);
        if (self.has_attached_mem_info) {
            arb.setMemInfoHook(self.prev_mem_info);
            self.prev_mem_info = null;
            self.has_attached_mem_info = false;
        }
    }

    /// Frees `model_name` and destroys the CUDA context when owned by this backend.
    pub fn deinitResources(self: *SingleSlotBase, label: []const u8) void {
        self.gpa.free(self.model_name);
        if (self.owns_context) {
            self.context.destroy() catch |err| log.warn("{s} ctx destroy failed: {t}", .{ label, err });
        }
    }

    /// Reads live card VRAM via `cuda.memInfo()`, preserving the last cached values on error.
    pub fn sampleCardMem(self: *const SingleSlotBase, label: []const u8) struct { used_mib: u64, total_mib: u64 } {
        if (cuda.memInfo()) |mem| {
            return .{
                .used_mib = (mem.total - mem.free) >> 20,
                .total_mib = mem.total >> 20,
            };
        } else |err| {
            log.debug("{s} cuda.memInfo failed: {t}", .{ label, err });
            return .{
                .used_mib = self.cached_vram_used_mib,
                .total_mib = self.cached_vram_total_mib,
            };
        }
    }

    /// Records non-zero decode/prefill throughput samples under `stats_mu`.
    pub fn recordTps(self: *SingleSlotBase, decode_tps: f64, prefill_tps: f64, require_positive: bool) void {
        self.stats_mu.lockUncancelable(self.io);
        defer self.stats_mu.unlock(self.io);
        if (!require_positive or decode_tps > 0.0) self.last_decode_tps = decode_tps;
        if (!require_positive or prefill_tps > 0.0) self.last_prefill_tps = prefill_tps;
    }

    /// Acquires exclusive single-slot engine access in FIFO order, reporting `queued`
    /// position ONLY when another request already holds the slot (`#188`).
    /// Returns `false` if cancelled while waiting in line.
    pub fn acquireEngineSlot(
        self: *SingleSlotBase,
        prog: ?*progress.RequestProgress,
        cancel_flag: ?*const std.atomic.Value(bool),
    ) bool {
        self.queue_mu.lockUncancelable(self.io);
        if (!self.slot_busy and self.waiter_len == 0) {
            self.slot_busy = true;
            self.queue_mu.unlock(self.io);
            self.engine_mu.lockUncancelable(self.io);
            _ = self.active_requests.fetchAdd(1, .acq_rel);
            return true;
        }
        const my_ticket = self.next_ticket;
        self.next_ticket +%= 1;
        var in_ring = false;
        if (self.waiter_len < self.waiters.len) {
            self.waiters[self.waiter_len] = my_ticket;
            self.waiter_len += 1;
            in_ring = true;
        }
        _ = self.queued_requests.fetchAdd(1, .acq_rel);
        while (true) {
            if (cancel_flag) |cf| {
                if (cf.load(.acquire)) {
                    if (in_ring) self.removeWaiterLocked(my_ticket);
                    _ = self.queued_requests.fetchSub(1, .acq_rel);
                    self.queue_cond.broadcast(self.io);
                    self.queue_mu.unlock(self.io);
                    return false;
                }
            }
            const is_front = if (in_ring) (self.waiter_len > 0 and self.waiters[0] == my_ticket) else (self.waiter_len == 0);
            if (!self.slot_busy and is_front) {
                if (in_ring) self.removeWaiterLocked(my_ticket);
                self.slot_busy = true;
                _ = self.queued_requests.fetchSub(1, .acq_rel);
                self.queue_cond.broadcast(self.io);
                self.queue_mu.unlock(self.io);
                self.engine_mu.lockUncancelable(self.io);
                _ = self.active_requests.fetchAdd(1, .acq_rel);
                return true;
            }
            const pos: u32 = self.waiterPosLocked(my_ticket);
            const total_q: u32 = @max(pos, self.queued_requests.load(.acquire));
            self.queue_mu.unlock(self.io);
            if (prog) |p| p.queued(pos, total_q);
            self.queue_mu.lockUncancelable(self.io);
            const front_now = if (in_ring) (self.waiter_len > 0 and self.waiters[0] == my_ticket) else (self.waiter_len == 0);
            if (!self.slot_busy and front_now) continue;
            if (cancel_flag) |cf| if (cf.load(.acquire)) continue;
            self.queue_cond.waitTimeout(self.io, &self.queue_mu, .{
                .duration = .{
                    .raw = std.Io.Duration.fromMilliseconds(25),
                    .clock = .awake,
                },
            }) catch |err| switch (err) {
                error.Timeout, error.Canceled => {},
            };
        }
    }

    fn waiterPosLocked(self: *const SingleSlotBase, ticket: u64) u32 {
        for (self.waiters[0..self.waiter_len], 0..) |t, idx| {
            if (t == ticket) return @intCast(idx + 1);
        }
        return @intCast(@max(self.waiter_len, 1));
    }

    fn removeWaiterLocked(self: *SingleSlotBase, ticket: u64) void {
        for (self.waiters[0..self.waiter_len], 0..) |t, idx| {
            if (t == ticket) {
                var j = idx;
                while (j + 1 < self.waiter_len) : (j += 1) {
                    self.waiters[j] = self.waiters[j + 1];
                }
                self.waiter_len -= 1;
                return;
            }
        }
    }

    /// Releases exclusive single-slot engine access and wakes the next FIFO waiter (`#188`).
    pub fn releaseEngineSlot(self: *SingleSlotBase) void {
        _ = self.active_requests.fetchSub(1, .acq_rel);
        self.engine_mu.unlock(self.io);
        self.queue_mu.lockUncancelable(self.io);
        self.slot_busy = false;
        self.queue_cond.broadcast(self.io);
        self.queue_mu.unlock(self.io);
    }

    /// Signals cooperative cancellation for an active or queued request, returning `true` if busy.
    pub fn cancelActive(self: *SingleSlotBase) bool {
        const had_active = self.active_requests.load(.acquire) > 0;
        const had_queued = self.queued_requests.load(.acquire) > 0;
        if (!had_active and !had_queued) return false;
        if (had_active) self.cancel_requested.store(true, .release);
        self.queue_mu.lockUncancelable(self.io);
        self.queue_cond.broadcast(self.io);
        self.queue_mu.unlock(self.io);
        return true;
    }

    /// Applies `/v1/vram/policy` updates to the active `VramArbiter` and mirrors bounds locally.
    pub fn applyVramPolicy(self: *SingleSlotBase, upd: llm_backend.VramPolicyUpdate) ?vram_arbiter.StatusSnapshot {
        const arb = self.activeArbiter();
        const st = llm_backend.applyPolicyToArbiter(arb, self.io, upd);
        if (upd.ceiling_mib != null) self.vram_ceiling_mib = arb.vram_ceiling_mib;
        if (upd.auto_vram != null) self.auto_vram = arb.auto_vram_enabled;
        return st;
    }

    /// Applies `/v1/vram/workflows` updates to the active `VramArbiter`.
    pub fn applyVramWorkflows(self: *SingleSlotBase, upd: llm_backend.VramWorkflowsUpdate) ?vram_arbiter.StatusSnapshot {
        return llm_backend.applyWorkflowsToArbiter(self.activeArbiter(), upd);
    }

    /// Returns monotonic awake wall clock in milliseconds.
    pub fn nowMs(self: *const SingleSlotBase) i64 {
        return metrics.nowMs(self.io);
    }

    fn queryCardMemHook(ctx: *anyopaque) ?vram_arbiter.CardMemSample {
        const self: *SingleSlotBase = @ptrCast(@alignCast(ctx));
        self.context.setCurrent() catch return null;
        const mem = cuda.memInfo() catch return null;
        return .{
            .used_mib = (mem.total - mem.free) >> 20,
            .total_mib = mem.total >> 20,
        };
    }
};
