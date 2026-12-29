//! NemoChonk serving hook re-exports (canonical `dflash.serve_hooks`, `#162`),
//! VRAM breakdown telemetry, and shared multi-slot speculative verification helper
//! reused by both native `MTP-1..3` (`serve_adapter.zig`) and `DFlash-2` (`dflash_decode.zig`).

const std = @import("std");
const cuda = @import("cuda");
const dflash = @import("dflash");
const engine_mod = @import("engine.zig");
const loader_mod = @import("loader.zig");

const Allocator = std.mem.Allocator;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const num_moe_blocks = loader_mod.num_moe_blocks;
const num_experts = loader_mod.num_experts;
const max_batch = engine_mod.max_batch;
const vocab_size = engine_mod.vocab_size;

/// Live VRAM and host-mmap breakdown for NemoChonk-Nano-95B-A7B.
pub const VramBreakdown = struct {
    dense_mib: u64 = 0,
    kv_dsa_mib: u64 = 0,
    hot_slabs_mib: u64 = 0,
    cold_mmap_mib: u64 = 0,
    hot_hit_pct: f64 = 0.0,
    hot_slabs: u32 = 0,
    total_experts: u32 = num_moe_blocks * num_experts,
};

/// Result of one host-side sampling call (`#130`, `#162`).
pub const SampleOutcome = dflash.serve_hooks.SampleOutcome;
/// Stack-resident stochastic draft proposal distribution `q(x)` (`#162`, `#164`).
pub const DraftDist = dflash.DraftDist;
/// Result of verifying one speculative draft proposal against target logits (`#162`).
pub const VerifyOutcome = dflash.serve_hooks.VerifyOutcome;
/// Pluggable host-side token sampler & dynamic logit mask hook (`#130`, `#162`).
pub const SampleHook = dflash.serve_hooks.SampleHook;
/// Live request phase progress callbacks forwarded into `MetricsStore` (`#134`, `#162`).
pub const ProgressHook = dflash.serve_hooks.ProgressHook;
/// Flow-control signal returned by `TokenSink.onTokenFn` (`#162`).
pub const TokenAction = dflash.serve_hooks.TokenAction;
/// Mid-generation thinking budget tracker (`#130`, `#162`).
pub const ThinkingBudgetState = dflash.serve_hooks.ThinkingBudgetState;

/// Lazily allocates or returns the reusable `[max_batch * vocab_size]f32` host logits buffer.
pub fn ensureHostLogitsBuf(gpa: Allocator, host_logits: *?[]f32) Allocator.Error![]f32 {
    if (host_logits.*) |hl| return hl;
    const buf = try gpa.alloc(f32, max_batch * vocab_size);
    host_logits.* = buf;
    return buf;
}

/// Verifies `k_draft` speculative draft tokens across `w = 1 + k_draft` target rows in
/// `eng.d_logits` (`preds[0..w]` pre-filled with GPU argmax). Uses 3-tier lazy host
/// logits (Tier 0 greedy `top1`, Tier 1 GPU Top-64 including masked JSON schema,
/// Tier 2 single-row DtoH) with speculative PDA lookahead (`#162`, `#197`).
pub fn verifyBatchSlots(
    gpa: Allocator,
    eng: *NemoChonkEngine,
    host_logits: *?[]f32,
    cur_pos: u32,
    w: usize,
    k_draft: usize,
    drafts: []const u32,
    draft_dists: []const DraftDist,
    use_stochastic: bool,
    sampler: ?SampleHook,
    think_close_id: u32,
    thinking_start: ThinkingBudgetState,
    preds: *[max_batch]u32,
    slot_ent: *[max_batch]f32,
) engine_mod.Error!usize {
    comptime std.debug.assert(max_batch <= 8);
    if (sampler) |hook| hook.specBegin();
    defer if (sampler) |hook| hook.specEnd();

    var acc: usize = 0;
    var sim_think = thinking_start;
    var copied_slot_mask: u8 = 0;
    var copied_topk = false;
    var tk_ids: [max_batch][64]u32 = undefined;
    var tk_vals: [max_batch][64]f32 = undefined;
    var hl_slice: []f32 = &.{};

    for (0..w) |slot| {
        var accepted_slot = false;
        const slot_pos = @as(usize, cur_pos) + 1 + slot;
        if (sim_think.shouldForceClose()) {
            preds[slot] = think_close_id;
            accepted_slot = (slot < k_draft and preds[slot] == drafts[slot]);
        } else if (sampler) |hook| {
            const blocks_spec = hook.blocksSpeculation(sim_think.in_thinking);
            const use_leviathan = use_stochastic and slot < k_draft and !blocks_spec and hook.verifyDraftTopKFn != null;
            if (use_leviathan) {
                var used_topk = false;
                if (!copied_topk) {
                    try eng.extractTopKLogits(w, &tk_ids, &tk_vals);
                    copied_topk = true;
                }
                if (hook.verifyDraftTopK(&draft_dists[slot], &tk_ids[slot], &tk_vals[slot], slot_pos, sim_think.in_thinking)) |vo| {
                    preds[slot] = vo.token;
                    slot_ent[slot] = vo.entropy;
                    accepted_slot = vo.accepted;
                    used_topk = true;
                }
                if (!used_topk) {
                    const row = try ensureSlotLogitsRow(gpa, eng, host_logits, &hl_slice, &copied_slot_mask, slot);
                    const vo = hook.verifyDraftFull(&draft_dists[slot], row, slot_pos, sim_think.in_thinking);
                    preds[slot] = vo.token;
                    slot_ent[slot] = vo.entropy;
                    accepted_slot = vo.accepted;
                }
            } else {
                const need_host = use_stochastic or blocks_spec or hook.blocksTop1(preds[slot], sim_think.in_thinking);
                if (need_host) {
                    var used_topk = false;
                    if (hook.sampleTopKFn != null and !blocks_spec) {
                        if (!copied_topk) {
                            try eng.extractTopKLogits(w, &tk_ids, &tk_vals);
                            copied_topk = true;
                        }
                        if (hook.sampleTopK(&tk_ids[slot], &tk_vals[slot], slot_pos, sim_think.in_thinking)) |out| {
                            preds[slot] = out.token;
                            slot_ent[slot] = out.entropy;
                            used_topk = true;
                        }
                    }
                    if (!used_topk) {
                        const row = try ensureSlotLogitsRow(gpa, eng, host_logits, &hl_slice, &copied_slot_mask, slot);
                        const out = hook.sample(row, slot_pos, sim_think.in_thinking);
                        preds[slot] = out.token;
                        slot_ent[slot] = out.entropy;
                    }
                }
                accepted_slot = (slot < k_draft and preds[slot] == drafts[slot]);
            }
        } else {
            accepted_slot = (slot < k_draft and preds[slot] == drafts[slot]);
        }

        if (accepted_slot) {
            const prev_in_think = sim_think.in_thinking;
            sim_think.onToken(drafts[slot]);
            if (sampler) |hook| hook.specAdvance(drafts[slot], prev_in_think);
            const triggers_mask = if (sampler) |hook| hook.triggersBoundary(drafts[slot], prev_in_think, sim_think.in_thinking) else false;
            const next_needs_boundary = triggers_mask or
                sim_think.shouldForceClose() or
                (if (sampler) |hook| hook.blocksSpeculation(sim_think.in_thinking) else false);
            if (next_needs_boundary) break;
            acc = slot + 1;
        } else {
            break;
        }
    }
    return acc;
}

fn ensureSlotLogitsRow(
    gpa: Allocator,
    eng: *NemoChonkEngine,
    host_logits: *?[]f32,
    hl_slice: *[]f32,
    copied_slot_mask: *u8,
    slot: usize,
) engine_mod.Error![]f32 {
    const slot_bit: u8 = @as(u8, 1) << @as(u3, @intCast(slot));
    if ((copied_slot_mask.* & slot_bit) == 0) {
        if (hl_slice.len == 0) hl_slice.* = try ensureHostLogitsBuf(gpa, host_logits);
        const src = eng.d_logits + @as(u64, slot) * vocab_size * @sizeOf(f32);
        try cuda.memory.copyDtoHAsync(
            std.mem.sliceAsBytes(hl_slice.*[slot * vocab_size .. (slot + 1) * vocab_size]),
            src,
            eng.stream,
        );
        try eng.stream.synchronize();
        copied_slot_mask.* |= slot_bit;
    }
    return hl_slice.*[slot * vocab_size .. (slot + 1) * vocab_size];
}

/// Trims speculative `drafts[0..k_draft]` at the first token disallowed by `hook`
/// or crossing a mask/thinking boundary (`#197`). If draft `0` is disallowed,
/// rescues up to `max_drafts` deterministic forced tokens via `hook.forcedTokens`
/// and updates `draft_dists` (when provided) to exact point-mass proposals.
pub fn trimDraftsForHook(
    hook: SampleHook,
    thinking: ThinkingBudgetState,
    drafts: []u32,
    draft_dists: ?[]DraftDist,
    k_draft: usize,
    max_drafts: usize,
) usize {
    const cap = @min(max_drafts, drafts.len);
    const n_in = @min(k_draft, cap);
    hook.specBegin();
    defer hook.specEnd();

    var sim_think = thinking;
    var accepted: usize = 0;
    for (0..n_in) |s| {
        const tid = drafts[s];
        if (!hook.allowsToken(tid, sim_think.in_thinking)) break;
        accepted = s + 1;
        const prev_think = sim_think.in_thinking;
        sim_think.onToken(tid);
        hook.specAdvance(tid, prev_think);
        if (hook.triggersBoundary(tid, prev_think, sim_think.in_thinking) or
            sim_think.shouldForceClose() or
            hook.blocksSpeculation(sim_think.in_thinking))
        {
            break;
        }
    }
    if (accepted == 0 and cap > 0 and !thinking.shouldForceClose() and !hook.blocksSpeculation(thinking.in_thinking)) {
        const n_forced = hook.forcedTokens(thinking.in_thinking, drafts[0..cap]);
        if (n_forced > 0) {
            if (draft_dists) |dists| {
                for (0..@min(n_forced, dists.len)) |s| {
                    dists[s] = dflash.sampling.buildDraftDistFromSlices(drafts[s], &.{}, &.{});
                }
            }
            return n_forced;
        }
    }
    return accepted;
}

/// Evaluates MTP-3 `d1` (`drafts[0]`) against `hook` before running `d2`/`d3` drafter passes (`#197`):
/// - If `d1` is disallowed, replaces `drafts[0..F]` with forced tokens (or `0`) and returns `F`.
/// - If `forced` yields `F >= 2` tokens and `d1 == forced[0]`, fills `drafts[1..F]` with
///   0 `d2`/`d3` drafter passes and returns `F`.
/// - If `d1` crosses a mask/thinking boundary, caps drafting at `1`.
/// - Returns `null` when normal adaptive `d2`/`d3` passes may run (then trim with `trimDraftsForHook`).
pub fn extendForcedDrafts(
    hook: SampleHook,
    thinking: ThinkingBudgetState,
    drafts: []u32,
    draft_dists: []DraftDist,
    max_drafts: usize,
) ?usize {
    const cap = @min(max_drafts, @min(drafts.len, draft_dists.len));
    if (cap == 0) return 0;
    if (thinking.shouldForceClose() or hook.blocksSpeculation(thinking.in_thinking)) return 0;

    const d1 = drafts[0];
    const d1_ok = hook.allowsToken(d1, thinking.in_thinking);

    var forced_buf: [max_batch]u32 = undefined;
    const f_cap = @min(cap, forced_buf.len);
    const n_forced = hook.forcedTokens(thinking.in_thinking, forced_buf[0..f_cap]);

    if (!d1_ok) {
        if (n_forced > 0) {
            for (0..n_forced) |s| {
                drafts[s] = forced_buf[s];
                draft_dists[s] = dflash.sampling.buildDraftDistFromSlices(forced_buf[s], &.{}, &.{});
            }
            return n_forced;
        }
        return 0;
    }

    if (n_forced >= 2 and forced_buf[0] == d1) {
        for (1..n_forced) |s| {
            drafts[s] = forced_buf[s];
            draft_dists[s] = dflash.sampling.buildDraftDistFromSlices(forced_buf[s], &.{}, &.{});
        }
        return n_forced;
    }

    var sim_think = thinking;
    const prev_t = sim_think.in_thinking;
    sim_think.onToken(d1);
    if (hook.triggersBoundary(d1, prev_t, sim_think.in_thinking) or
        sim_think.shouldForceClose() or
        hook.blocksSpeculation(sim_think.in_thinking))
    {
        return 1;
    }
    return null;
}

test "trimDraftsForHook trims invalid tails and rescues refused draft 0 with forced tokens (#197)" {
    const MockCtx = struct {
        step: usize = 0,
        saved: usize = 0,
        allowed: [4]u32 = .{ 10, 20, 30, 40 },
        forced: []const u32 = &.{ 10, 20, 30 },

        fn sampleFn(_: *anyopaque, _: []f32, _: usize, _: bool) SampleOutcome {
            return .{ .token = 10 };
        }
        fn allowsFn(ctx: *anyopaque, tok: u32, _: bool) bool {
            const m: *@This() = @ptrCast(@alignCast(ctx));
            return m.step < m.allowed.len and tok == m.allowed[m.step];
        }
        fn beginFn(ctx: *anyopaque) void {
            const m: *@This() = @ptrCast(@alignCast(ctx));
            m.saved = m.step;
        }
        fn advFn(ctx: *anyopaque, _: u32, _: bool) void {
            const m: *@This() = @ptrCast(@alignCast(ctx));
            m.step += 1;
        }
        fn endFn(ctx: *anyopaque) void {
            const m: *@This() = @ptrCast(@alignCast(ctx));
            m.step = m.saved;
        }
        fn forcedFn(ctx: *anyopaque, _: bool, out: []u32) usize {
            const m: *@This() = @ptrCast(@alignCast(ctx));
            const n = @min(m.forced.len, out.len);
            @memcpy(out[0..n], m.forced[0..n]);
            return n;
        }
        fn blocksSpecFn(_: *anyopaque, _: bool) bool {
            return false;
        }
    };

    var mock: MockCtx = .{};
    const hook: SampleHook = .{
        .ctx = &mock,
        .sampleFn = MockCtx.sampleFn,
        .blocksSpeculationFn = MockCtx.blocksSpecFn,
        .allowsTokenFn = MockCtx.allowsFn,
        .specBeginFn = MockCtx.beginFn,
        .specAdvanceFn = MockCtx.advFn,
        .specEndFn = MockCtx.endFn,
        .forcedTokensFn = MockCtx.forcedFn,
    };
    const tb: ThinkingBudgetState = .{};

    // Valid prefix trimmed at first bad draft.
    var d1 = [_]u32{ 10, 20, 99, 40 };
    try std.testing.expectEqual(@as(usize, 2), trimDraftsForHook(hook, tb, &d1, null, 4, 4));
    try std.testing.expectEqual(@as(usize, 0), mock.step);

    // Refused draft 0 rescued with forced tokens + point-mass DraftDists.
    var d2 = [_]u32{ 99, 20, 30 };
    var dists: [3]DraftDist = @splat(.{});
    try std.testing.expectEqual(@as(usize, 3), trimDraftsForHook(hook, tb, &d2, &dists, 3, 3));
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, &d2);
    try std.testing.expectEqual(@as(u32, 10), dists[0].token);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dists[0].token_prob, 1e-6);

    // MTP-3 extendForcedDrafts: d1 == forced[0] extends to 3 tokens with 0 d2/d3 passes!
    var d3 = [_]u32{ 10, 0, 0 };
    var dists3: [3]DraftDist = .{ .{ .token = 10, .token_prob = 0.7, .len = 1 }, .{}, .{} };
    try std.testing.expectEqual(@as(?usize, 3), extendForcedDrafts(hook, tb, &d3, &dists3, 3));
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, &d3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), dists3[0].token_prob, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), dists3[1].token_prob, 1e-6);
}
