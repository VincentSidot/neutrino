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
/// `eng.d_logits` (`preds[0..w]` pre-filled with GPU argmax). Supports exact lossless
/// Leviathan rejection sampling (GPU top-64 fast path + full-vocab fallback), greedy
/// top-1 equality, `ThinkingBudgetState` soft close, and mask boundary stops (`#162`).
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
    var acc: usize = 0;
    var sim_think = thinking_start;
    var copied_host_logits = false;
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
            const need_mask = hook.needsHostLogits(sim_think.in_thinking);
            const use_leviathan = use_stochastic and slot < k_draft and !need_mask and hook.verifyDraftTopKFn != null;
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
                    if (!copied_host_logits) {
                        hl_slice = try ensureHostLogitsBuf(gpa, host_logits);
                        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(hl_slice[0 .. w * vocab_size]), eng.d_logits, eng.stream);
                        try eng.stream.synchronize();
                        copied_host_logits = true;
                    }
                    const vo = hook.verifyDraftFull(&draft_dists[slot], hl_slice[slot * vocab_size .. (slot + 1) * vocab_size], slot_pos, sim_think.in_thinking);
                    preds[slot] = vo.token;
                    slot_ent[slot] = vo.entropy;
                    accepted_slot = vo.accepted;
                }
            } else {
                const need_host = use_stochastic or need_mask or hook.blocksTop1(preds[slot], sim_think.in_thinking);
                if (need_host) {
                    var used_topk = false;
                    if (hook.sampleTopKFn != null and !need_mask) {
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
                        if (!copied_host_logits) {
                            hl_slice = try ensureHostLogitsBuf(gpa, host_logits);
                            try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(hl_slice[0 .. w * vocab_size]), eng.d_logits, eng.stream);
                            try eng.stream.synchronize();
                            copied_host_logits = true;
                        }
                        const out = hook.sample(hl_slice[slot * vocab_size .. (slot + 1) * vocab_size], slot_pos, sim_think.in_thinking);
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
            const triggers_mask = if (sampler) |hook| hook.triggersBoundary(drafts[slot], prev_in_think, sim_think.in_thinking) else false;
            const next_needs_boundary = triggers_mask or
                sim_think.shouldForceClose() or
                (if (sampler) |hook| hook.needsHostLogits(sim_think.in_thinking) else false);
            if (next_needs_boundary) break;
            acc = slot + 1;
        } else {
            break;
        }
    }
    return acc;
}
