//! Multi-token target verify (`W <= 4`) + native sequential MTP-3 speculative
//! decoding (`mtp_layers.0`) for NemoChonk-Nano-95B-A7B (`#121`).
//!
//! Exploits:
//! - **4x dense weight amortization** (`gemvQ8BatchKernel`: reads `4.15 GiB` once for `W=4`)
//! - **Deduplicated Hot GPU & Cold CPU MXFP4 routing** across all `W` tokens
//! - **Shortcut-MoE GPU↔CPU overlap** on both target verify and MTP-3 draft layers
//! - **Exact GDP state snapshots & 1-launch rollback** (`100%` bit-exact lossless greedy parity)
//! - **Fused MTP KV catch-up + Draft-1 pass** (zero redundant MTP forwards)

const std = @import("std");
const cuda = @import("cuda");
const engine_mod = @import("engine.zig");
const pool_mod = @import("cpu_mxfp4_pool.zig");
const cache_mod = @import("expert_cache.zig");
const dsa_mod = @import("dsa_indexer.zig");
const dflash_hooks = @import("dflash_hooks.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const NemoChonkEngine = engine_mod.NemoChonkEngine;
const ColdBatchJob = pool_mod.ColdBatchJob;

const eps: f32 = 1e-5;
const routed_scale: f32 = 3.16;
const cold_sentinel: u16 = 0xffff;
const dim = engine_mod.dim;
const vocab_size = engine_mod.vocab_size;
const max_batch = engine_mod.max_batch;
const max_batch_experts = engine_mod.max_batch_experts;
const router_weights_off = engine_mod.router_weights_off;
const router_in_off = engine_mod.router_in_off;

/// Result of one batched target forward pass (`stepBatch`, `W in 1..4`).
pub const BatchVerifyResult = struct {
    /// Verified greedy next-token predictions `pred[0..n_tok]`.
    preds: [max_batch]u32 = @splat(0),
    /// Exact logit confidence margins `top1 - top2` for each slot `0..n_tok`.
    margins: [max_batch]f32 = @splat(0.0),
    hot_experts: u32 = 0,
    cold_experts: u32 = 0,
    uniq_hot: u32 = 0,
    uniq_cold: u32 = 0,
    uniq_pcie: u32 = 0,
    promoted: u32 = 0,
    cpu_wait_us: u64 = 0,
};

/// Result of one MTP draft step (`mtpStepBatchWithMargin`).
pub const DraftResult = struct {
    token: u32 = 0,
    margin: f32 = 0.0,
};

/// Result and telemetry of a lossless MTP-3 speculative generation run.
pub const MtpGenStats = struct {
    /// Total tokens emitted (guaranteed bit-exact with single-token greedy decode).
    tokens_emitted: u32 = 0,
    /// Number of target verify passes executed.
    verify_rounds: u32 = 0,
    /// Rounds executed at each draft depth (`K = 1, 2, 3`).
    rounds_k1: u32 = 0,
    rounds_k2: u32 = 0,
    rounds_k3: u32 = 0,
    /// Total draft tokens proposed across all rounds.
    drafts_proposed: u32 = 0,
    /// Total draft tokens accepted across all rounds.
    drafts_accepted: u32 = 0,
    /// Wall-clock nanoseconds spent in target `stepBatch` verifies.
    verify_ns: i96 = 0,
    /// Wall-clock nanoseconds spent in MTP-3 drafting + KV catch-up.
    draft_ns: i96 = 0,
    /// Cumulative hot/cold MoE expert slots during verifies.
    hot_experts: u64 = 0,
    cold_experts: u64 = 0,
    /// Cumulative experts promoted (async + O(1) ring swap) during generation.
    promoted: u32 = 0,
    /// Cumulative CPU wait microseconds during verifies.
    cpu_wait_us: u64 = 0,
    /// Empirical draft acceptance vs margin bins (`<0.5, <1, <2, <3.5, <6, >=6`).
    d1_margin_prop: [6]u32 = @splat(0),
    d1_margin_acc: [6]u32 = @splat(0),
    d2_margin_prop: [6]u32 = @splat(0),
    d2_margin_acc: [6]u32 = @splat(0),
    d3_margin_prop: [6]u32 = @splat(0),
    d3_margin_acc: [6]u32 = @splat(0),
};

fn marginBin(m: f32) usize {
    if (m < 0.5) return 0;
    if (m < 1.0) return 1;
    if (m < 2.0) return 2;
    if (m < 3.5) return 3;
    if (m < 6.0) return 4;
    return 5;
}

const PromoteItem = struct { slot: u8, eid: u16 };

const PcieColdBatch = struct {
    n_pcie: usize = 0,
    eids: [max_batch_experts]u16 = undefined,
    counts: [max_batch_experts]u8 = undefined,
    toks: [max_batch_experts][max_batch]u8 = undefined,
    weights: [max_batch_experts][max_batch]f32 = undefined,
};

/// Helper: partitions `W * 10` routed experts for one MoE layer (`moe_slot`) into
/// deduplicated GPU Hot lists, PCIe-streamed GPU Cold lists, and CPU Cold batch
/// jobs according to `eng.cfg.cold_policy`, dispatches CPU immediately, and uploads
/// Hot metadata into GPU scratch.
fn routeAndDispatchBatchMoE(
    eng: *NemoChonkEngine,
    moe_slot: u8,
    n_tok: usize,
    record_prefill_hist: bool,
    top_ids: []const u32, // [n_tok * 10]
    top_weights: []const f32, // [n_tok * 10]
    routed_in: []const [768]f32, // [n_tok]
    promote_queue: []PromoteItem,
    promote_len: *usize,
    out_n_uniq_hot: *u32,
    out_n_hot_slots: *u32,
    out_has_gpu_mask: *u32,
    out_has_cpu_mask: *u32,
    out_n_cold_jobs: *usize,
    out_pcie_cold: *PcieColdBatch,
    stats_hot: *u32,
    stats_cold: *u32,
    stats_uniq_hot: *u32,
    stats_uniq_cold: *u32,
    stats_uniq_pcie: *u32,
) cuda.Error!void {
    _ = try eng.cache.pollAsync();
    eng.cache.policy.decaySlot(moe_slot, n_tok);

    // Deduplicate hot experts (`slab_idx`) and cold experts (`eid`) across `n_tok` tokens.
    // Write directly into pinned `host_xfer[65536..]` as ONE contiguous `HotBatchMeta` (`8320 B`)!
    const meta: *engine_mod.HotBatchMeta = @ptrCast(@alignCast(eng.host_xfer[65536..][0..@sizeOf(engine_mod.HotBatchMeta)].ptr));
    var n_uniq_hot: u32 = 0;
    var hot_h1_cursor: u32 = 0;

    var cold_eids: [max_batch_experts]u16 = undefined;
    var cold_all: [max_batch_experts]ColdBatchJob = undefined;
    var n_cold_uniq: usize = 0;

    var has_gpu_mask: u32 = 0;
    var has_cpu_mask: u32 = 0;

    for (0..n_tok) |tok| {
        const bit: u32 = @as(u32, 1) << @intCast(tok);
        for (0..10) |ki| {
            const eid: u16 = @intCast(top_ids[tok * 10 + ki]);
            const wt = top_weights[tok * 10 + ki];
            if (record_prefill_hist) {
                eng.cache.policy.recordPrefillAccess(moe_slot, eid, wt);
            } else {
                eng.cache.policy.recordAccess(moe_slot, eid, wt);
            }
            const slab = eng.cache.policy.slab_map[moe_slot][eid];
            if (slab != cold_sentinel) {
                has_gpu_mask |= bit;
                stats_hot.* += 1;

                var u_idx: u32 = n_uniq_hot;
                for (0..n_uniq_hot) |u| {
                    if (meta.uniq_slabs[u] == slab) {
                        u_idx = @intCast(u);
                        break;
                    }
                }
                if (u_idx == n_uniq_hot) {
                    meta.uniq_slabs[u_idx] = slab;
                    meta.uniq_counts[u_idx] = 0;
                    n_uniq_hot += 1;
                }
                const c = meta.uniq_counts[u_idx];
                const oslot = hot_h1_cursor;
                hot_h1_cursor += 1;
                meta.uniq_toks[u_idx * max_batch + c] = @intCast(tok);
                meta.uniq_out_slots[u_idx * max_batch + c] = oslot;
                meta.uniq_weights[u_idx * max_batch + c] = wt;
                meta.uniq_counts[u_idx] = c + 1;
            } else {
                stats_cold.* += 1;
                var c_idx: usize = n_cold_uniq;
                for (0..n_cold_uniq) |ci| {
                    if (cold_eids[ci] == eid) {
                        c_idx = ci;
                        break;
                    }
                }
                if (c_idx == n_cold_uniq) {
                    cold_eids[c_idx] = eid;
                    if (eng.ckpt.is_g8i8) {
                        const g8p = eng.ckpt.g8i8_experts.?[moe_slot][eid];
                        cold_all[c_idx] = .{
                            .w1_q = g8p.w1,
                            .w1_s = g8p.w1,
                            .w2_q = g8p.w2,
                            .w2_s = g8p.w2,
                            .n_tok = 0,
                        };
                    } else {
                        const ptrs = eng.ckpt.experts[moe_slot][eid];
                        cold_all[c_idx] = .{
                            .w1_q = ptrs.w1_q,
                            .w1_s = ptrs.w1_s,
                            .w2_q = ptrs.w2_q,
                            .w2_s = ptrs.w2_s,
                            .n_tok = 0,
                        };
                    }
                    n_cold_uniq += 1;
                }
                const ct = cold_all[c_idx].n_tok;
                cold_all[c_idx].tokens[ct] = @intCast(tok);
                cold_all[c_idx].weights[ct] = wt;
                cold_all[c_idx].n_tok = ct + 1;
            }
        }
    }

    // Optional drafter hot-only fast path (`100%` lossless — verified by target `stepBatch`!).
    const full_tok_mask: u32 = (@as(u32, 1) << @intCast(n_tok)) - 1;
    const skip_drafter_cold = (moe_slot == engine_mod.mtp_moe_slot) and
        eng.cfg.drafter_hot_only and
        (has_gpu_mask == full_tok_mask) and
        (hot_h1_cursor >= @as(u32, @intCast(n_tok)) * 6);

    out_pcie_cold.n_pcie = 0;
    var cpu_jobs: [max_batch_experts]ColdBatchJob = undefined;
    var cpu_eids: [max_batch_experts]u16 = undefined;
    var n_cpu_jobs: usize = 0;
    var cpu_h1_cursor: u8 = 0;

    if (skip_drafter_cold) {
        if (eng.cfg.enable_promotion) {
            for (0..n_cold_uniq) |ci| {
                if (eng.cfg.async_promotion) {
                    eng.cache.policy.enqueueCandidate(moe_slot, cold_eids[ci]);
                } else if (promote_len.* < promote_queue.len) {
                    promote_queue[promote_len.*] = .{ .slot = moe_slot, .eid = cold_eids[ci] };
                    promote_len.* += 1;
                }
            }
        }
    } else if (n_cold_uniq > 0) {
        const allow_pcie_here = (moe_slot != engine_mod.mtp_moe_slot) or (eng.cpu_pool.n_workers == 0);
        const has_ring = eng.cache.policy.num_ring > 0;
        var n_pcie: usize = 0;

        // Deterministic W-invariant routing: each cold expert's backend (GPU PCIe DMA vs
        // CPU AVX2) depends ONLY on `(cold_policy, expert_id)`, guaranteeing 100% bit-exact
        // lossless speculative parity across `W in {1, 2, 3, 4}` in every mode!
        for (0..n_cold_uniq) |ci| {
            const eid = cold_eids[ci];
            const use_pcie = allow_pcie_here and cache_mod.shouldUsePcieCold(
                eng.cfg.cold_policy,
                eid,
                eng.cpu_pool.n_workers,
                has_ring,
            );
            if (use_pcie) {
                const job = cold_all[ci];
                out_pcie_cold.eids[n_pcie] = eid;
                out_pcie_cold.counts[n_pcie] = job.n_tok;
                out_pcie_cold.toks[n_pcie] = job.tokens;
                out_pcie_cold.weights[n_pcie] = job.weights;
                for (0..job.n_tok) |ti| {
                    has_gpu_mask |= (@as(u32, 1) << @intCast(job.tokens[ti]));
                }
                n_pcie += 1;
            } else {
                const job = cold_all[ci];
                for (0..job.n_tok) |ti| {
                    has_cpu_mask |= (@as(u32, 1) << @intCast(job.tokens[ti]));
                }
                cpu_eids[n_cpu_jobs] = eid;
                cpu_jobs[n_cpu_jobs] = job;
                n_cpu_jobs += 1;
                if (eng.cfg.enable_promotion) {
                    if (eng.cfg.async_promotion) {
                        eng.cache.policy.enqueueCandidate(moe_slot, eid);
                    } else if (promote_len.* < promote_queue.len) {
                        promote_queue[promote_len.*] = .{ .slot = moe_slot, .eid = eid };
                        promote_len.* += 1;
                    }
                }
            }
        }
        // Canonical `eid`-ascending order for CPU cold jobs too -> 100% bit-identical FP32
        // summation order across any `W in {1..4}` and any draft token sequence!
        {
            var ci: usize = 1;
            while (ci < n_cpu_jobs) : (ci += 1) {
                const key_eid = cpu_eids[ci];
                const key_job = cpu_jobs[ci];
                var cj: usize = ci;
                while (cj > 0 and cpu_eids[cj - 1] > key_eid) : (cj -= 1) {
                    cpu_eids[cj] = cpu_eids[cj - 1];
                    cpu_jobs[cj] = cpu_jobs[cj - 1];
                }
                cpu_eids[cj] = key_eid;
                cpu_jobs[cj] = key_job;
            }
            for (0..n_cpu_jobs) |j| {
                cpu_jobs[j].h1_base = cpu_h1_cursor;
                cpu_h1_cursor += cpu_jobs[j].n_tok;
            }
        }
        // Canonical `eid`-ascending order guarantees identical FP32 summation order in
        // `mxfp4HotW2AccumBatchKernel` across `W in {1, 2, 3, 4}` (100% bit-exact parity
        // even on razor-thin logit ties in `.silent` and `.balanced`!).
        var si: usize = 1;
        while (si < n_pcie) : (si += 1) {
            const key_eid = out_pcie_cold.eids[si];
            const key_cnt = out_pcie_cold.counts[si];
            const key_toks = out_pcie_cold.toks[si];
            const key_wts = out_pcie_cold.weights[si];
            var sj: usize = si;
            while (sj > 0 and out_pcie_cold.eids[sj - 1] > key_eid) : (sj -= 1) {
                out_pcie_cold.eids[sj] = out_pcie_cold.eids[sj - 1];
                out_pcie_cold.counts[sj] = out_pcie_cold.counts[sj - 1];
                out_pcie_cold.toks[sj] = out_pcie_cold.toks[sj - 1];
                out_pcie_cold.weights[sj] = out_pcie_cold.weights[sj - 1];
            }
            out_pcie_cold.eids[sj] = key_eid;
            out_pcie_cold.counts[sj] = key_cnt;
            out_pcie_cold.toks[sj] = key_toks;
            out_pcie_cold.weights[sj] = key_wts;
        }
        out_pcie_cold.n_pcie = n_pcie;
    }

    stats_uniq_hot.* += n_uniq_hot;
    stats_uniq_cold.* += @intCast(n_cold_uniq);
    stats_uniq_pcie.* += @intCast(out_pcie_cold.n_pcie);
    out_n_uniq_hot.* = n_uniq_hot;
    out_n_hot_slots.* = hot_h1_cursor;
    out_has_gpu_mask.* = has_gpu_mask;
    out_has_cpu_mask.* = has_cpu_mask;
    out_n_cold_jobs.* = n_cpu_jobs;

    // DISPATCH CPU COLD EXPERTS IMMEDIATELY — OVERLAPS WITH ENTIRE ATTENTION + SHARED + HOT!
    if (n_cpu_jobs > 0) {
        eng.cpu_pool.dispatchBatch(routed_in, cpu_jobs[0..n_cpu_jobs]);
    }

    // Canonical `slab`-ascending order guarantees identical FP32 summation order in
    // `mxfp4HotW2AccumBatchKernel` across `W in {1..8}`!
    {
        var hi: usize = 1;
        while (hi < n_uniq_hot) : (hi += 1) {
            const key_slab = meta.uniq_slabs[hi];
            const key_cnt = meta.uniq_counts[hi];
            var key_toks: [max_batch]u32 = undefined;
            var key_outs: [max_batch]u32 = undefined;
            var key_wts: [max_batch]f32 = undefined;
            for (0..max_batch) |c| {
                key_toks[c] = meta.uniq_toks[hi * max_batch + c];
                key_outs[c] = meta.uniq_out_slots[hi * max_batch + c];
                key_wts[c] = meta.uniq_weights[hi * max_batch + c];
            }
            var hj: usize = hi;
            while (hj > 0 and meta.uniq_slabs[hj - 1] > key_slab) : (hj -= 1) {
                meta.uniq_slabs[hj] = meta.uniq_slabs[hj - 1];
                meta.uniq_counts[hj] = meta.uniq_counts[hj - 1];
                for (0..max_batch) |c| {
                    meta.uniq_toks[hj * max_batch + c] = meta.uniq_toks[(hj - 1) * max_batch + c];
                    meta.uniq_out_slots[hj * max_batch + c] = meta.uniq_out_slots[(hj - 1) * max_batch + c];
                    meta.uniq_weights[hj * max_batch + c] = meta.uniq_weights[(hj - 1) * max_batch + c];
                }
            }
            meta.uniq_slabs[hj] = key_slab;
            meta.uniq_counts[hj] = key_cnt;
            for (0..max_batch) |c| {
                meta.uniq_toks[hj * max_batch + c] = key_toks[c];
                meta.uniq_out_slots[hj * max_batch + c] = key_outs[c];
                meta.uniq_weights[hj * max_batch + c] = key_wts[c];
            }
        }
    }

    // Build per-token hot slot tables in canonical `slab_id` ascending order for
    // deterministic L2-resident split-expert reduction in `routedEpilogueSplitBatchKernel`.
    meta.tok_hot_counts = @splat(0);
    for (0..n_uniq_hot) |u| {
        const cnt = meta.uniq_counts[u];
        for (0..cnt) |c| {
            const t = meta.uniq_toks[u * max_batch + c];
            const k = meta.tok_hot_counts[t];
            meta.tok_hot_slots[t * 10 + k] = meta.uniq_out_slots[u * max_batch + c];
            meta.tok_hot_counts[t] = k + 1;
        }
    }

    // Upload entire deduplicated GPU hot-expert table in ONE single async HtoD DMA (`8672 B`)!
    if (n_uniq_hot > 0) {
        try cuda.memory.copyHtoDAsync(eng.d_hot_meta, eng.host_xfer[65536..][0..@sizeOf(engine_mod.HotBatchMeta)], eng.stream);
    }
}

/// Streams `pcie_cold.n_pcie` cold experts over `copy_stream` via pipelined
/// pack+HtoD DMA (overlapped with Attention + Shared + Hot GPU MoE already queued on
/// `eng.stream`!), executes them on GPU, and promotes eligible experts via O(1) swap!
fn launchPcieColdBatch(
    eng: *NemoChonkEngine,
    moe_slot: u8,
    w_u32: u32,
    pcie_cold: *const PcieColdBatch,
    had_hot: bool,
    promoted_out: *u32,
) cuda.Error!void {
    if (pcie_cold.n_pcie == 0) return;
    const ring_cap: usize = eng.cache.policy.num_ring;
    const k_w1_b = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w1_batch else eng.k.mxfp4_hot_w1_batch;
    const k_w2_b = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w2_accum_batch else eng.k.mxfp4_hot_w2_accum_batch;
    const w1_grid_x: u32 = if (eng.ckpt.is_g8i8) 128 else 1024;
    const w1_block_x: u32 = if (eng.ckpt.is_g8i8) 256 else 128;

    var wave_idx: usize = 0;
    var w0: usize = 0;
    while (w0 < pcie_cold.n_pcie) : (wave_idx += 1) {
        const w1 = @min(pcie_cold.n_pcie, w0 + ring_cap);
        const wave_n = w1 - w0;
        var h1_cursor: u32 = 0;
        const meta_off: usize = 96 * 1024 + (wave_idx & 7) * 16384;
        const cmeta: *engine_mod.HotBatchMeta = @ptrCast(@alignCast(eng.host_xfer[meta_off..][0..@sizeOf(engine_mod.HotBatchMeta)].ptr));

        var ring_slots: [cache_mod.num_ring_slabs]usize = undefined;
        for (0..wave_n) |r| {
            const idx = w0 + r;
            const rpos = eng.cache.cold_ring_cursor;
            eng.cache.cold_ring_cursor = (rpos + 1) % ring_cap;
            ring_slots[r] = rpos;
            const slab_idx = try eng.cache.stageColdToRing(&eng.ckpt, rpos, moe_slot, pcie_cold.eids[idx], eng.cfg.cold_policy == .silent);
            const cnt: u32 = pcie_cold.counts[idx];
            cmeta.uniq_slabs[r] = slab_idx;
            cmeta.uniq_counts[r] = cnt;
            for (0..cnt) |ti| {
                cmeta.uniq_toks[r * max_batch + ti] = pcie_cold.toks[idx][ti];
                cmeta.uniq_out_slots[r * max_batch + ti] = h1_cursor;
                cmeta.uniq_weights[r * max_batch + ti] = pcie_cold.weights[idx][ti];
                h1_cursor += 1;
            }
        }

        // Upload compact wave metadata on `eng.stream`, wait for PCIe DMA on GPU, execute!
        try cuda.memory.copyHtoDAsync(eng.d_cold_meta, eng.host_xfer[meta_off..][0..@sizeOf(engine_mod.HotBatchMeta)], eng.stream);
        for (0..wave_n) |r| try eng.cache.waitColdRingH2D(eng.stream, ring_slots[r]);

        try cuda.launch(k_w1_b, .{
            .grid = .{ .x = w1_grid_x, .y = @intCast(wave_n) },
            .block = .{ .x = w1_block_x },
            .stream = eng.stream,
        }, .{ eng.slab_pool, eng.d_cold_slabs, eng.d_cold_counts, eng.d_cold_toks, eng.d_cold_out_slots, eng.d_routed_in_q8, eng.d_routed_in_sc, eng.d_hot_h1 });
        try eng.launchMoeInputQuant(eng.d_hot_h1, eng.d_hot_h1_q8, eng.d_hot_h1_sc, h1_cursor * 4096);
        const accum_mode: u32 = if (had_hot or w0 > 0) 1 else 0;
        try cuda.launch(k_w2_b, .{
            .grid = .{ .x = 384 },
            .block = .{ .x = 64 },
            .stream = eng.stream,
        }, .{ eng.slab_pool, eng.d_cold_slabs, eng.d_cold_counts, eng.d_cold_toks, eng.d_cold_out_slots, eng.d_cold_weights, eng.d_hot_h1_q8, eng.d_hot_h1_sc, eng.d_gpu_acc, @as(u32, @intCast(wave_n)), w_u32, accum_mode });

        // O(1) zero-double-copy promotion BEFORE recording `ev_cold_comp`!
        for (0..wave_n) |r| {
            const idx = w0 + r;
            if (eng.cfg.enable_promotion) {
                if (eng.cache.policy.tryClaimRingPromotion(ring_slots[r], moe_slot, pcie_cold.eids[idx])) {
                    promoted_out.* += 1;
                }
            }
            try eng.cache.recordColdRingComp(eng.stream, ring_slots[r]);
        }

        w0 = w1;
    }
}

/// Restores all 32 GDP layers' SSM & conv states to snapshot `keep_idx` (`0..7`).
pub fn rollbackGdp(eng: *NemoChonkEngine, keep_idx: u32) cuda.Error!void {
    std.debug.assert(keep_idx < max_batch);
    try cuda.launch(eng.k.gdp_ssm_rollback, .{
        .grid = .{ .x = engine_mod.num_gdp_blocks * 24 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.gdp_ssm_state, eng.gdp_ssm_snap, keep_idx });
    try cuda.launch(eng.k.gdp_conv_rollback, .{
        .grid = .{ .x = engine_mod.num_gdp_blocks * 66 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.gdp_conv_state, eng.gdp_conv_snap, keep_idx });
}

/// Runs ONE batched 40-block forward pass over `tokens` (`1 <= tokens.len <= 8`)
/// starting at `pos0`, saving GDP rollback snapshots and `d_target_h[0..W]`.
pub fn stepBatch(eng: *NemoChonkEngine, tokens: []const u32, pos0: u32) engine_mod.Error!BatchVerifyResult {
    return stepBatchInternal(eng, tokens, pos0, false, null);
}

/// Verifies a speculative draft block (`1 <= tokens.len <= 8`) starting at `pos0`,
/// saving GDP `H=3` rollback snapshots (`0..W-1`) and capturing the 5 post-block
/// `block_readout` taps (`[0, 10, 19, 29, 39]`) into `taps_out` when non-null
/// (or into `eng.taps_dev` when `eng.tap_capture_enabled == true`).
pub fn verifyDraftBlock(
    eng: *NemoChonkEngine,
    tokens: []const u32,
    pos0: u32,
    taps_out: ?DevicePtr,
) engine_mod.Error!BatchVerifyResult {
    return stepBatchInternal(eng, tokens, pos0, false, taps_out);
}

fn stepBatchInternal(
    eng: *NemoChonkEngine,
    tokens: []const u32,
    pos0: u32,
    record_prefill_hist: bool,
    taps_out: ?DevicePtr,
) engine_mod.Error!BatchVerifyResult {
    const n_tok = tokens.len;
    std.debug.assert(n_tok >= 1 and n_tok <= max_batch);
    if (pos0 + n_tok > eng.cfg.max_ctx) return error.ContextFull;
    try eng.ensureKvCapacity(@intCast(pos0 + n_tok));
    eng.kv_used_len = @max(eng.kv_used_len, @as(u32, @intCast(pos0 + n_tok)));
    const w_u32: u32 = @intCast(n_tok);
    const active_taps: ?DevicePtr = taps_out orelse (if (eng.tap_capture_enabled) eng.taps_dev else null);

    var res = BatchVerifyResult{};
    var promote_queue: [engine_mod.num_moe_blocks * max_batch_experts]PromoteItem = undefined;
    var promote_len: usize = 0;

    // 1. CPU mmap embeddings for all W tokens -> broadcast to 3 streams each via pinned async HtoD
    const emb_base: usize = 256 * 1024;
    for (tokens, 0..) |tid, t| {
        var emb: [dim]f32 = undefined;
        eng.ckpt.lookupEmbedF32(tid, &emb);
        const eb = std.mem.sliceAsBytes(&emb);
        const dst_off = emb_base + t * 3 * dim * 4;
        @memcpy(eng.host_xfer[dst_off..][0 .. dim * 4], eb);
        @memcpy(eng.host_xfer[dst_off + dim * 4 ..][0 .. dim * 4], eb);
        @memcpy(eng.host_xfer[dst_off + 2 * dim * 4 ..][0 .. dim * 4], eb);
    }
    try cuda.memory.copyHtoDAsync(eng.d_streams, eng.host_xfer[emb_base..][0 .. n_tok * 3 * dim * 4], eng.stream);

    // 2. Run all 40 decoder blocks (with fused wideWrite+wideReadNormQ8 across block & stage boundaries!)
    var prev_read_done: bool = false;
    for (eng.ckpt.blocks, 0..) |bw, bi| {
        const sp = bw.spec;
        var n_uniq_hot: u32 = 0;
        var n_hot_slots: u32 = 0;
        var has_gpu_mask: u32 = 0;
        var has_cpu_mask: u32 = 0;
        var n_cold_jobs: usize = 0;
        var pcie_cold = PcieColdBatch{};
        const need_tap = active_taps != null and dflash_hooks.tapSlotForBlock(bi) != null;

        // Next block/final readout targets for end-of-block fused write+read (when `!need_tap`)
        const next_read_logit: DevicePtr = if (bi + 1 < eng.ckpt.blocks.len) blk: {
            const nbw = eng.ckpt.blocks[bi + 1];
            break :blk if (nbw.spec.ffn == .moe) nbw.moe_ffn.shortcut_read_logit else nbw.attn_read_logit;
        } else eng.ckpt.wide_readout_logit;
        const next_norm: DevicePtr = if (bi + 1 < eng.ckpt.blocks.len) blk: {
            const nbw = eng.ckpt.blocks[bi + 1];
            break :blk if (nbw.spec.ffn == .moe) nbw.moe_ffn.shortcut_norm else nbw.attn_norm;
        } else eng.ckpt.final_norm;
        const next_out_f32: DevicePtr = if (bi + 1 < eng.ckpt.blocks.len) eng.d_x_f32 else eng.d_target_h;

        // --- A. Shortcut MoE Prologue (PRE-attention, ZERO-BUBBLE async `#137`!) ---
        if (sp.ffn == .moe) {
            if (!prev_read_done) {
                try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                    .grid = .{ .x = w_u32 },
                    .block = .{ .x = 768 },
                    .stream = eng.stream,
                }, .{ eng.d_streams, bw.moe_ffn.shortcut_read_logit, bw.moe_ffn.shortcut_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, eps });
            }
            prev_read_done = false;

            try eng.launchGemvQ8FusedMoePro(bw.moe_ffn.gate, w_u32);
            try cuda.launch(eng.k.router_topk_batch, .{
                .grid = .{ .x = w_u32 },
                .block = .{ .x = 32 },
                .stream = eng.stream,
            }, .{ eng.d_router_logits, bw.moe_ffn.router_biases, eng.d_top_ids, eng.d_top_weights, routed_scale });
            try eng.launchMoeInputQuant(eng.d_routed_in, eng.d_routed_in_q8, eng.d_routed_in_sc, w_u32 * 768);

            const rin_b = n_tok * 768 * 4;
            // Single contiguous async DtoH copy of (top_ids @ +0, top_weights @ +512, routed_in @ +1024);
            // record `router_ev` WITHOUT stalling the stream so Mixer + Shared launch immediately!
            try cuda.memory.copyDtoHAsync(eng.host_xfer[0 .. router_in_off + rin_b], eng.d_top_ids, eng.stream);
            try eng.router_ev.record(eng.stream);
        }

        // --- B. Mixer (GDP with snapshots or NoPE MQA) — queued immediately with ZERO GPU bubble! ---
        if (!prev_read_done) {
            try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
                .grid = .{ .x = w_u32 },
                .block = .{ .x = 768 },
                .stream = eng.stream,
            }, .{ eng.d_streams, bw.attn_read_logit, bw.attn_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, eps });
        }
        prev_read_done = false;

        if (sp.mixer == .gdp) {
            try eng.launchGemvQ8FusedGdp(bw.gdp.wq, w_u32);

            const conv_layer_b: usize = 16896 * 3 * 4;
            const ssm_layer_b: usize = 24 * 64 * 128 * 4;
            const conv_ptr = eng.gdp_conv_state + @as(usize, sp.mixer_slot) * conv_layer_b;
            const conv_snap_ptr = eng.gdp_conv_snap + @as(usize, sp.mixer_slot) * max_batch * conv_layer_b;
            const ssm_ptr = eng.gdp_ssm_state + @as(usize, sp.mixer_slot) * ssm_layer_b;
            const ssm_snap_ptr = eng.gdp_ssm_snap + @as(usize, sp.mixer_slot) * max_batch * ssm_layer_b;

            try cuda.launch(eng.k.gdp_conv_silu_batch, .{
                .grid = .{ .x = 66 },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ eng.d_q_raw, eng.d_k_raw, eng.d_v_raw, conv_ptr, conv_snap_ptr, bw.gdp.conv_w, eng.d_qkv_act, w_u32 });

            try cuda.launch(eng.k.gdp_delta_fast, .{
                .grid = .{ .x = 24, .y = 16 },
                .block = .{ .x = 128 },
                .stream = eng.stream,
            }, .{ eng.d_qkv_act, eng.d_decay, eng.d_beta, bw.gdp.a_log, bw.gdp.dt_bias, ssm_ptr, ssm_snap_ptr, eng.d_attn_out, w_u32, @as(u32, 1) });

            try cuda.launch(eng.k.gdp_o_norm_q8, .{
                .grid = .{ .x = 24, .y = w_u32 },
                .block = .{ .x = 64 },
                .stream = eng.stream,
            }, .{ eng.d_attn_out, eng.d_gate, bw.gdp.o_norm, eng.d_x_q8, eng.d_x_sc, eps });
            try eng.launchGemvQ8Batch(bw.gdp.wo, eng.d_x_q8, eng.d_x_sc, eng.d_mixer_out, dim, 1536, w_u32, 0);
        } else {
            try eng.launchGemvQ8FusedMqa(bw.mqa.wq, w_u32);

            const use_sparse = try eng.dsa_state.scoreAndSelectTopK(
                eng,
                bw.mqa.indexer,
                sp.mixer_slot,
                eng.d_x_f32,
                eng.d_x_q8,
                eng.d_x_sc,
                pos0,
                w_u32,
            );
            const kc_ptr = eng.mqa_k_cache + @as(usize, sp.mixer_slot) * eng.mqa_kv_layer_stride;
            const vc_ptr = eng.mqa_v_cache + @as(usize, sp.mixer_slot) * eng.mqa_kv_layer_stride;
            try eng.dsa_state.runMqaAttention(
                eng,
                eng.d_q_raw,
                eng.d_k_raw,
                eng.d_v_raw,
                kc_ptr,
                vc_ptr,
                eng.d_attn_out,
                pos0,
                w_u32,
                use_sparse,
            );

            try eng.launchQuantQ8(eng.d_attn_out, eng.d_x_q8, eng.d_x_sc, w_u32 * 4096);
            try eng.launchGemvQ8Batch(bw.mqa.wo, eng.d_x_q8, eng.d_x_sc, eng.d_mixer_out, dim, 4096, w_u32, 0);
        }

        // --- C. FFN (Dense or Shared + Deduplicated Hot GPU MoE + CPU Cold MoE join) ---
        if (sp.ffn == .dense) {
            try cuda.launch(eng.k.wide_write_read_norm_q8_batch, .{
                .grid = .{ .x = w_u32 },
                .block = .{ .x = 768 },
                .stream = eng.stream,
            }, .{ eng.d_streams, eng.d_mixer_out, eng.d_mixer_out, bw.attn_write_logit, bw.attn_ret_logit, @as(u32, 0), bw.dense_ffn.read_logit, bw.dense_ffn.norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, eps });
            try eng.launchGemvQ8Batch(bw.dense_ffn.w1, eng.d_x_q8, eng.d_x_sc, eng.d_ffn_h1, 12288, dim, w_u32, 1);
            try eng.launchQuantQ8(eng.d_ffn_h1, eng.d_x_q8, eng.d_x_sc, w_u32 * 12288);
            try eng.launchGemvQ8Batch(bw.dense_ffn.w2, eng.d_x_q8, eng.d_x_sc, eng.d_shared_out, dim, 12288, w_u32, 0);
            if (!need_tap) {
                try cuda.launch(eng.k.wide_write_read_norm_q8_batch, .{
                    .grid = .{ .x = w_u32 },
                    .block = .{ .x = 768 },
                    .stream = eng.stream,
                }, .{ eng.d_streams, eng.d_shared_out, eng.d_shared_out, bw.dense_ffn.write_logit, bw.dense_ffn.ret_logit, @as(u32, 0), next_read_logit, next_norm, next_out_f32, eng.d_x_q8, eng.d_x_sc, eps });
                prev_read_done = true;
            } else {
                try cuda.launch(eng.k.wide_write_batch, .{
                    .grid = .{ .x = 12, .y = w_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ eng.d_streams, eng.d_shared_out, eng.d_shared_out, bw.dense_ffn.write_logit, bw.dense_ffn.ret_logit, @as(u32, 0) });
            }
            // End of Dense blocks (block 11): GPU has ~4.0 ms of queued Dense compute with
            // 0 MoE/DDR4 traffic -> pump up to 2 async swaps with literal 0.00 ms stall!
            if (bw.spec.block_idx == 11 and eng.cfg.enable_promotion and eng.cfg.async_promotion and eng.cache.policy.hasQueuedCandidates()) {
                res.promoted += try eng.cache.pumpAsync(&eng.ckpt, eng.stream, 2, false);
            }
        } else if (sp.ffn == .moe) {
            // Queue Shared Expert BEFORE waiting on `router_ev` so GPU stays 100% busy!
            try cuda.launch(eng.k.wide_write_read_norm_q8_batch, .{
                .grid = .{ .x = w_u32 },
                .block = .{ .x = 768 },
                .stream = eng.stream,
            }, .{ eng.d_streams, eng.d_mixer_out, eng.d_mixer_out, bw.attn_write_logit, bw.attn_ret_logit, @as(u32, 0), bw.moe_ffn.ffn_read_logit, bw.moe_ffn.ffn_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, eps });
            try eng.launchGemvQ8Batch(bw.moe_ffn.shared_w1, eng.d_x_q8, eng.d_x_sc, eng.d_ffn_h1, 4096, dim, w_u32, 1);
            try eng.launchQuantQ8(eng.d_ffn_h1, eng.d_x_q8, eng.d_x_sc, w_u32 * 4096);
            try eng.launchGemvQ8Batch(bw.moe_ffn.shared_w2, eng.d_x_q8, eng.d_x_sc, eng.d_shared_out, dim, 4096, w_u32, 0);

            // Wait ONLY on `router_ev` while GPU executes Mixer + Shared Expert in parallel!
            try eng.syncEvent(eng.router_ev);
            const ids_b = n_tok * 10 * 4;
            const wts_b = n_tok * 10 * 4;
            const rin_b = n_tok * 768 * 4;
            const top_ids: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, eng.host_xfer[0..ids_b]));
            const top_wts: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, eng.host_xfer[router_weights_off..][0..wts_b]));
            const routed_in: []const [768]f32 = @alignCast(std.mem.bytesAsSlice([768]f32, eng.host_xfer[router_in_off..][0..rin_b]));

            try routeAndDispatchBatchMoE(
                eng,
                sp.moe_slot,
                n_tok,
                record_prefill_hist,
                top_ids,
                top_wts,
                routed_in,
                &promote_queue,
                &promote_len,
                &n_uniq_hot,
                &n_hot_slots,
                &has_gpu_mask,
                &has_cpu_mask,
                &n_cold_jobs,
                &pcie_cold,
                &res.hot_experts,
                &res.cold_experts,
                &res.uniq_hot,
                &res.uniq_cold,
                &res.uniq_pcie,
            );

            const use_g8_split = eng.ckpt.is_g8i8 and n_uniq_hot > 0;
            if (n_uniq_hot > 0) {
                const k_w1_b = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w1_batch else eng.k.mxfp4_hot_w1_batch;
                const w1_grid_x: u32 = if (eng.ckpt.is_g8i8) 128 else 1024;
                const w1_block_x: u32 = if (eng.ckpt.is_g8i8) 256 else 128;
                try cuda.launch(k_w1_b, .{
                    .grid = .{ .x = w1_grid_x, .y = n_uniq_hot },
                    .block = .{ .x = w1_block_x },
                    .stream = eng.stream,
                }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_toks, eng.d_hot_out_slots, eng.d_routed_in_q8, eng.d_routed_in_sc, eng.d_hot_h1 });
                try eng.launchMoeInputQuant(eng.d_hot_h1, eng.d_hot_h1_q8, eng.d_hot_h1_sc, n_hot_slots * 4096);
                if (use_g8_split) {
                    try cuda.launch(eng.k.g8i8_hot_w2_split_batch, .{
                        .grid = .{ .x = 96, .y = n_uniq_hot },
                        .block = .{ .x = 256 },
                        .stream = eng.stream,
                    }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_out_slots, eng.d_hot_weights, eng.d_hot_h1_q8, eng.d_hot_h1_sc, eng.d_hot_w2_part });
                } else {
                    try cuda.launch(eng.k.mxfp4_hot_w2_accum_batch, .{
                        .grid = .{ .x = 384 },
                        .block = .{ .x = 64 },
                        .stream = eng.stream,
                    }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_toks, eng.d_hot_out_slots, eng.d_hot_weights, eng.d_hot_h1_q8, eng.d_hot_h1_sc, eng.d_gpu_acc, n_uniq_hot, w_u32, @as(u32, 0) });
                }
            }

            var has_pcie_mask: u32 = 0;
            if (pcie_cold.n_pcie > 0) {
                for (0..pcie_cold.n_pcie) |pi| {
                    for (0..pcie_cold.counts[pi]) |ti| {
                        has_pcie_mask |= (@as(u32, 1) << @intCast(pcie_cold.toks[pi][ti]));
                    }
                }
                try launchPcieColdBatch(eng, sp.moe_slot, w_u32, &pcie_cold, !use_g8_split and n_uniq_hot > 0, &res.promoted);
            } else if (n_cold_jobs == 0 and eng.cfg.enable_promotion and eng.cfg.async_promotion and eng.cache.policy.hasQueuedCandidates()) {
                // 100%-hot MoE layer: CPU is idle while GPU runs Attention + Shared + Hot (~0.35 ms) -> 0.00 ms stall!
                res.promoted += try eng.cache.pumpAsync(&eng.ckpt, eng.stream, 1, false);
            }

            if (n_cold_jobs > 0) {
                const t_w0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                const cpu_acc = eng.cpu_pool.waitBatch();
                const t_w1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                if (t_w1 > t_w0) res.cpu_wait_us += @intCast(@divTrunc(t_w1 - t_w0, 1000));
                const cpu_off: usize = 32 * 1024;
                const cpu_bytes = n_tok * 768 * 4;
                @memcpy(eng.host_xfer[cpu_off..][0..cpu_bytes], std.mem.sliceAsBytes(cpu_acc[0..n_tok]));
                try cuda.memory.copyHtoDAsync(eng.d_cpu_acc, eng.host_xfer[cpu_off..][0..cpu_bytes], eng.stream);
            }

            if (use_g8_split) {
                try cuda.launch(eng.k.routed_epilogue_split_batch, .{
                    .grid = .{ .x = w_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ eng.d_hot_w2_part, eng.d_hot_tok_slots, eng.d_hot_tok_counts, eng.d_gpu_acc, eng.d_cpu_acc, bw.moe_ffn.latent_norm, eng.d_x_q8, eng.d_x_sc, has_pcie_mask, has_cpu_mask, eps });
            } else {
                try cuda.launch(eng.k.routed_epilogue_batch, .{
                    .grid = .{ .x = w_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ eng.d_gpu_acc, eng.d_cpu_acc, bw.moe_ffn.latent_norm, eng.d_x_q8, eng.d_x_sc, has_gpu_mask, has_cpu_mask, eps });
            }
            try eng.launchGemvQ8Batch(bw.moe_ffn.up_proj, eng.d_x_q8, eng.d_x_sc, eng.d_routed_out, dim, 768, w_u32, 0);
            if (!need_tap) {
                try cuda.launch(eng.k.wide_write_read_norm_q8_batch, .{
                    .grid = .{ .x = w_u32 },
                    .block = .{ .x = 768 },
                    .stream = eng.stream,
                }, .{ eng.d_streams, eng.d_routed_out, eng.d_shared_out, bw.moe_ffn.ffn_write_logit, bw.moe_ffn.ffn_ret_logit, @as(u32, 1), next_read_logit, next_norm, next_out_f32, eng.d_x_q8, eng.d_x_sc, eps });
                prev_read_done = true;
            } else {
                try cuda.launch(eng.k.wide_write_batch, .{
                    .grid = .{ .x = 12, .y = w_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ eng.d_streams, eng.d_routed_out, eng.d_shared_out, bw.moe_ffn.ffn_write_logit, bw.moe_ffn.ffn_ret_logit, @as(u32, 1) });
            }

            // On cold domain-switch layers (n_cold_jobs >= 2), also pump after CPU workers go idle
            // so cold domains (e.g., Prose -> Code) rapidly converge to 90%+ hit rate!
            if (n_cold_jobs >= 2 and pcie_cold.n_pcie == 0 and eng.cfg.enable_promotion and eng.cfg.async_promotion and eng.cache.policy.hasQueuedCandidates()) {
                res.promoted += try eng.cache.pumpAsync(&eng.ckpt, eng.stream, 1, false);
            }
        } else {
            // `sp.ffn == .none`: mixer write is the end-of-block write!
            if (!need_tap) {
                try cuda.launch(eng.k.wide_write_read_norm_q8_batch, .{
                    .grid = .{ .x = w_u32 },
                    .block = .{ .x = 768 },
                    .stream = eng.stream,
                }, .{ eng.d_streams, eng.d_mixer_out, eng.d_mixer_out, bw.attn_write_logit, bw.attn_ret_logit, @as(u32, 0), next_read_logit, next_norm, next_out_f32, eng.d_x_q8, eng.d_x_sc, eps });
                prev_read_done = true;
            } else {
                try cuda.launch(eng.k.wide_write_batch, .{
                    .grid = .{ .x = 12, .y = w_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ eng.d_streams, eng.d_mixer_out, eng.d_mixer_out, bw.attn_write_logit, bw.attn_ret_logit, @as(u32, 0) });
            }
        }

        // Optional DFlash-2 post-block `block_readout` tap capture (`[0, 10, 19, 29, 39]`; 0 overhead when disabled!)
        if (active_taps) |taps_ptr| {
            if (dflash_hooks.tapSlotForBlock(bi)) |tap_idx| {
                try cuda.launch(eng.k.wide_readout_tap_batch, .{
                    .grid = .{ .x = 12, .y = w_u32 },
                    .block = .{ .x = 256 },
                    .stream = eng.stream,
                }, .{ eng.d_streams, eng.ckpt.wide_readout_logit, taps_ptr + tap_idx * dflash_hooks.tap_slot_bytes });
            }
        }
    }

    // 3. Final Wide Readout + RMSNorm -> save `d_target_h[0..W]` for MTP-3 -> LM Head -> Argmax
    if (!prev_read_done) {
        try cuda.launch(eng.k.wide_read_norm_q8_batch, .{
            .grid = .{ .x = w_u32 },
            .block = .{ .x = 768 },
            .stream = eng.stream,
        }, .{ eng.d_streams, eng.ckpt.wide_readout_logit, eng.ckpt.final_norm, eng.d_target_h, eng.d_x_q8, eng.d_x_sc, eps });
    }

    try eng.launchGemvQ8Batch(eng.ckpt.lm_head, eng.d_x_q8, eng.d_x_sc, eng.d_logits, vocab_size, dim, w_u32, 0);
    try cuda.launch(eng.k.argmax_stage1_batch, .{
        .grid = .{ .x = 256, .y = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_logits, eng.d_am_val, eng.d_am_idx, eng.d_am_val2, @as(u32, vocab_size) });
    try cuda.launch(eng.k.argmax_stage2_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_am_val, eng.d_am_idx, eng.d_am_val2, eng.d_best_id, eng.d_best_val, eng.d_best_margin });

    // Single 48-byte contiguous DtoH copy: [id(0..16), val(16..32), margin(32..48)]
    try cuda.memory.copyDtoHAsync(eng.host_xfer[0 .. max_batch * 12], eng.d_best_id, eng.stream);
    try eng.syncStream();
    const ids_out: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, eng.host_xfer[0 .. max_batch * 4]));
    const margins_out: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, eng.host_xfer[max_batch * 8 .. max_batch * 12]));
    for (0..n_tok) |t| {
        res.preds[t] = ids_out[t];
        res.margins[t] = margins_out[t];
    }

    // Optional online promotion: async mode ONLY polls finished swaps here (`0.00 ms` stall;
    // all launches overlap inside Dense & 100%-hot MoE layers above!).
    if (eng.cfg.enable_promotion and eng.num_slabs > 0) {
        if (eng.cfg.async_promotion) {
            res.promoted += try eng.cache.pollAsync();
        } else {
            const limit: usize = if (eng.cfg.max_promote_per_token == 0)
                promote_len
            else
                @min(promote_len, eng.cfg.max_promote_per_token);
            for (promote_queue[0..limit]) |item| {
                if (try eng.promoteExpert(item.slot, item.eid)) res.promoted += 1;
            }
        }
    }
    eng.syncSlabTelemetry();

    return res;
}

/// Runs the 1-layer native MTP-3 drafter (`mtp_layers.0`) over `tokens` (`1..4`)
/// paired with device hidden states `d_h_in [W * 3072]` at MTP KV positions
/// `mtp_pos0 .. mtp_pos0 + W - 1`. Writes post-`mtp_norm` hidden states into
/// `d_mtp_h_out [W * 3072]` and, when `predict_last` is true, computes `lm_head`
/// ONLY for the last slot `W - 1` and returns the greedy draft token ID!
pub fn mtpStepBatch(
    eng: *NemoChonkEngine,
    tokens: []const u32,
    d_h_in: DevicePtr,
    mtp_pos0: u32,
    predict_last: bool,
) engine_mod.Error!u32 {
    const dr = try mtpStepBatchWithMargin(eng, tokens, d_h_in, mtp_pos0, predict_last, false);
    return dr.token;
}

/// Same as `mtpStepBatch`, overriding slot 0's token embedding with `emb0_override`
/// when `tokens[0]` is a multimodal `[IMG]` placeholder (`#193`).
pub fn mtpStepBatchWithEmbed(
    eng: *NemoChonkEngine,
    tokens: []const u32,
    emb0_override: ?*const [dim]f32,
    d_h_in: DevicePtr,
    mtp_pos0: u32,
    predict_last: bool,
) engine_mod.Error!u32 {
    const dr = try mtpStepBatchImpl(eng, tokens, emb0_override, d_h_in, mtp_pos0, predict_last, false);
    return dr.token;
}

/// Same as `mtpStepBatch`, also returning the exact global `margin = top1 - top2`
/// logit confidence gap for adaptive MTP depth (`K in {1, 2, 3}`).
pub fn mtpStepBatchWithMargin(
    eng: *NemoChonkEngine,
    tokens: []const u32,
    d_h_in: DevicePtr,
    mtp_pos0: u32,
    predict_last: bool,
    record_prefill_hist: bool,
) engine_mod.Error!DraftResult {
    return mtpStepBatchImpl(eng, tokens, null, d_h_in, mtp_pos0, predict_last, record_prefill_hist);
}

fn mtpStepBatchImpl(
    eng: *NemoChonkEngine,
    tokens: []const u32,
    emb0_override: ?*const [dim]f32,
    d_h_in: DevicePtr,
    mtp_pos0: u32,
    predict_last: bool,
    record_prefill_hist: bool,
) engine_mod.Error!DraftResult {
    const n_tok = tokens.len;
    std.debug.assert(n_tok >= 1 and n_tok <= max_batch);
    std.debug.assert(eng.ckpt.has_mtp and eng.mtp_k_cache != 0);
    if (mtp_pos0 + n_tok > eng.cfg.max_ctx) return error.ContextFull;
    try eng.ensureKvCapacity(@intCast(mtp_pos0 + n_tok));
    eng.kv_used_len = @max(eng.kv_used_len, @as(u32, @intCast(mtp_pos0 + n_tok)));
    const w_u32: u32 = @intCast(n_tok);
    const mtp = eng.ckpt.mtp;

    // 1. Lookup embeddings from mmap (or multimodal override on slot 0) -> upload to `d_mtp_emb`
    const emb_base: usize = 256 * 1024;
    for (tokens, 0..) |tid, t| {
        if (t == 0 and emb0_override != null) {
            @memcpy(eng.host_xfer[emb_base .. emb_base + dim * 4], std.mem.sliceAsBytes(emb0_override.?));
        } else {
            var emb: [dim]f32 = undefined;
            eng.ckpt.lookupEmbedF32(tid, &emb);
            @memcpy(eng.host_xfer[emb_base + t * dim * 4 ..][0 .. dim * 4], std.mem.sliceAsBytes(&emb));
        }
    }
    try cuda.memory.copyHtoDAsync(eng.d_mtp_emb, eng.host_xfer[emb_base..][0 .. n_tok * dim * 4], eng.stream);

    // 2. [RMSNorm(e, norm_e), RMSNorm(h, norm_h)] -> Q8 [W, 6144] -> mtp_linear -> d_mtp_res [W, 3072]
    try cuda.launch(eng.k.mtp_input_prep, .{
        .grid = .{ .x = w_u32, .y = 2 },
        .block = .{ .x = 256 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_emb, d_h_in, mtp.norm_e, mtp.norm_h, eng.d_x_q8, eng.d_x_sc, eps });
    try eng.launchGemvQ8Batch(mtp.linear, eng.d_x_q8, eng.d_x_sc, eng.d_mtp_res, dim, dim * 2, w_u32, 0);

    // 3. Shortcut MoE prologue from PRE-attention `d_mtp_res` (ZERO-BUBBLE async `#137`!)
    try cuda.launch(eng.k.rms_norm_q8_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 768 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_res, eng.d_mtp_res, eng.d_mtp_res, mtp.shortcut_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, @as(u32, 0), eps });
    try eng.launchGemvQ8FusedMoePro(mtp.gate, w_u32);
    try cuda.launch(eng.k.router_topk_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 32 },
        .stream = eng.stream,
    }, .{ eng.d_router_logits, mtp.router_biases, eng.d_top_ids, eng.d_top_weights, routed_scale });
    try eng.launchMoeInputQuant(eng.d_routed_in, eng.d_routed_in_q8, eng.d_routed_in_sc, w_u32 * 768);

    const ids_b = n_tok * 10 * 4;
    const wts_b = n_tok * 10 * 4;
    const rin_b = n_tok * 768 * 4;
    try cuda.memory.copyDtoHAsync(eng.host_xfer[0 .. router_in_off + rin_b], eng.d_top_ids, eng.stream);
    try eng.router_ev.record(eng.stream);

    // 4. Single-layer NoPE MQA attention + Shared Expert queued BEFORE waiting on `router_ev`!
    try cuda.launch(eng.k.rms_norm_q8_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 768 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_res, eng.d_mtp_res, eng.d_mtp_res, mtp.attn_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, @as(u32, 0), eps });
    try eng.launchGemvQ8FusedMqa(mtp.wq, w_u32);

    const mtp_use_sparse = try eng.dsa_state.scoreAndSelectTopK(
        eng,
        mtp.indexer,
        dsa_mod.mtp_slot,
        eng.d_x_f32,
        eng.d_x_q8,
        eng.d_x_sc,
        mtp_pos0,
        w_u32,
    );
    try eng.dsa_state.runMqaAttention(
        eng,
        eng.d_q_raw,
        eng.d_k_raw,
        eng.d_v_raw,
        eng.mtp_k_cache,
        eng.mtp_v_cache,
        eng.d_attn_out,
        mtp_pos0,
        w_u32,
        mtp_use_sparse,
    );
    try eng.launchQuantQ8(eng.d_attn_out, eng.d_x_q8, eng.d_x_sc, w_u32 * 4096);
    try eng.launchGemvQ8Batch(mtp.wo, eng.d_x_q8, eng.d_x_sc, eng.d_mixer_out, dim, 4096, w_u32, 0);

    // 5. Residual add (`d_mtp_res += d_mixer_out`) + ffn_norm -> Shared Expert
    try cuda.launch(eng.k.rms_norm_q8_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 768 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_res, eng.d_mixer_out, eng.d_mixer_out, mtp.ffn_norm, eng.d_x_f32, eng.d_x_q8, eng.d_x_sc, @as(u32, 1), eps });
    try eng.launchGemvQ8Batch(mtp.shared_w1, eng.d_x_q8, eng.d_x_sc, eng.d_ffn_h1, 4096, dim, w_u32, 1);
    try eng.launchQuantQ8(eng.d_ffn_h1, eng.d_x_q8, eng.d_x_sc, w_u32 * 4096);
    try eng.launchGemvQ8Batch(mtp.shared_w2, eng.d_x_q8, eng.d_x_sc, eng.d_shared_out, dim, 4096, w_u32, 0);

    try eng.syncEvent(eng.router_ev);
    const top_ids: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, eng.host_xfer[0..ids_b]));
    const top_wts: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, eng.host_xfer[router_weights_off..][0..wts_b]));
    const routed_in: []const [768]f32 = @alignCast(std.mem.bytesAsSlice([768]f32, eng.host_xfer[router_in_off..][0..rin_b]));

    var promote_queue: [max_batch_experts]PromoteItem = undefined;
    var promote_len: usize = 0;
    var n_uniq_hot: u32 = 0;
    var n_hot_slots: u32 = 0;
    var has_gpu_mask: u32 = 0;
    var has_cpu_mask: u32 = 0;
    var n_cold_jobs: usize = 0;
    var pcie_cold = PcieColdBatch{};
    var d_h: u32 = 0;
    var d_c: u32 = 0;
    var d_uh: u32 = 0;
    var d_uc: u32 = 0;
    var d_up: u32 = 0;
    var d_prom: u32 = 0;

    try routeAndDispatchBatchMoE(
        eng,
        engine_mod.mtp_moe_slot,
        n_tok,
        record_prefill_hist,
        top_ids,
        top_wts,
        routed_in,
        &promote_queue,
        &promote_len,
        &n_uniq_hot,
        &n_hot_slots,
        &has_gpu_mask,
        &has_cpu_mask,
        &n_cold_jobs,
        &pcie_cold,
        &d_h,
        &d_c,
        &d_uh,
        &d_uc,
        &d_up,
    );

    const use_g8_split = eng.ckpt.is_g8i8 and n_uniq_hot > 0;
    if (n_uniq_hot > 0) {
        const k_w1_b = if (eng.ckpt.is_g8i8) eng.k.g8i8_hot_w1_batch else eng.k.mxfp4_hot_w1_batch;
        const w1_grid_x: u32 = if (eng.ckpt.is_g8i8) 128 else 1024;
        const w1_block_x: u32 = if (eng.ckpt.is_g8i8) 256 else 128;
        try cuda.launch(k_w1_b, .{
            .grid = .{ .x = w1_grid_x, .y = n_uniq_hot },
            .block = .{ .x = w1_block_x },
            .stream = eng.stream,
        }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_toks, eng.d_hot_out_slots, eng.d_routed_in_q8, eng.d_routed_in_sc, eng.d_hot_h1 });
        try eng.launchMoeInputQuant(eng.d_hot_h1, eng.d_hot_h1_q8, eng.d_hot_h1_sc, n_hot_slots * 4096);
        if (use_g8_split) {
            try cuda.launch(eng.k.g8i8_hot_w2_split_batch, .{
                .grid = .{ .x = 96, .y = n_uniq_hot },
                .block = .{ .x = 256 },
                .stream = eng.stream,
            }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_out_slots, eng.d_hot_weights, eng.d_hot_h1_q8, eng.d_hot_h1_sc, eng.d_hot_w2_part });
        } else {
            try cuda.launch(eng.k.mxfp4_hot_w2_accum_batch, .{
                .grid = .{ .x = 384 },
                .block = .{ .x = 64 },
                .stream = eng.stream,
            }, .{ eng.slab_pool, eng.d_hot_slabs, eng.d_hot_counts, eng.d_hot_toks, eng.d_hot_out_slots, eng.d_hot_weights, eng.d_hot_h1_q8, eng.d_hot_h1_sc, eng.d_gpu_acc, n_uniq_hot, w_u32, @as(u32, 0) });
        }
    }

    var has_pcie_mask: u32 = 0;
    if (pcie_cold.n_pcie > 0) {
        for (0..pcie_cold.n_pcie) |pi| {
            for (0..pcie_cold.counts[pi]) |ti| {
                has_pcie_mask |= (@as(u32, 1) << @intCast(pcie_cold.toks[pi][ti]));
            }
        }
        try launchPcieColdBatch(eng, engine_mod.mtp_moe_slot, w_u32, &pcie_cold, !use_g8_split and n_uniq_hot > 0, &d_prom);
    }

    if (n_cold_jobs > 0) {
        const cpu_acc = eng.cpu_pool.waitBatch();
        const cpu_off: usize = 32 * 1024;
        const cpu_bytes = n_tok * 768 * 4;
        @memcpy(eng.host_xfer[cpu_off..][0..cpu_bytes], std.mem.sliceAsBytes(cpu_acc[0..n_tok]));
        try cuda.memory.copyHtoDAsync(eng.d_cpu_acc, eng.host_xfer[cpu_off..][0..cpu_bytes], eng.stream);
    }

    if (use_g8_split) {
        try cuda.launch(eng.k.routed_epilogue_split_batch, .{
            .grid = .{ .x = w_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ eng.d_hot_w2_part, eng.d_hot_tok_slots, eng.d_hot_tok_counts, eng.d_gpu_acc, eng.d_cpu_acc, mtp.latent_norm, eng.d_x_q8, eng.d_x_sc, has_pcie_mask, has_cpu_mask, eps });
    } else {
        try cuda.launch(eng.k.routed_epilogue_batch, .{
            .grid = .{ .x = w_u32 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ eng.d_gpu_acc, eng.d_cpu_acc, mtp.latent_norm, eng.d_x_q8, eng.d_x_sc, has_gpu_mask, has_cpu_mask, eps });
    }
    try eng.launchGemvQ8Batch(mtp.up_proj, eng.d_x_q8, eng.d_x_sc, eng.d_routed_out, dim, 768, w_u32, 0);

    // 6. Final residual add (`d_mtp_res += routed + shared`) + `mtp_norm` -> `d_mtp_h_out` & `d_x_q8`
    try cuda.launch(eng.k.rms_norm_q8_batch, .{
        .grid = .{ .x = w_u32 },
        .block = .{ .x = 768 },
        .stream = eng.stream,
    }, .{ eng.d_mtp_res, eng.d_routed_out, eng.d_shared_out, mtp.final_norm, eng.d_mtp_h_out, eng.d_x_q8, eng.d_x_sc, @as(u32, 2), eps });

    var out = DraftResult{};
    if (predict_last) {
        // Run compact Q4_0 draft LM head (432 MiB, 2x faster, 100% lossless!) on the LAST slot ONLY
        const last = n_tok - 1;
        const xq_last = eng.d_x_q8 + last * (dim / 4) * 4;
        const xs_last = eng.d_x_sc + last * (dim / 32) * 4;
        try cuda.launch(eng.k.gemv_q4_0, .{
            .grid = .{ .x = (vocab_size + 3) / 4 },
            .block = .{ .x = 128 },
            .stream = eng.stream,
        }, .{ eng.ckpt.lm_head_q4, xq_last, xs_last, eng.d_logits, @as(u32, vocab_size), @as(u32, dim) });
        try cuda.launch(eng.k.argmax_stage1_batch, .{
            .grid = .{ .x = 256, .y = 1 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ eng.d_logits, eng.d_am_val, eng.d_am_idx, eng.d_am_val2, @as(u32, vocab_size) });
        try cuda.launch(eng.k.argmax_stage2_batch, .{
            .grid = .{ .x = 1 },
            .block = .{ .x = 256 },
            .stream = eng.stream,
        }, .{ eng.d_am_val, eng.d_am_idx, eng.d_am_val2, eng.d_best_id, eng.d_best_val, eng.d_best_margin });
        // Single 48-byte contiguous DtoH copy: [id(0..16), val(16..32), margin(32..48)]
        try cuda.memory.copyDtoHAsync(eng.host_xfer[0 .. max_batch * 12], eng.d_best_id, eng.stream);
        try eng.syncStream();
        out.token = std.mem.readInt(u32, eng.host_xfer[0..4], .little);
        out.margin = @bitCast(std.mem.readInt(u32, eng.host_xfer[max_batch * 8 ..][0..4], .little));
    } else {
        try eng.syncStream();
    }

    // Async mode ONLY polls finished swaps here (`0.00 ms` draft stall; `mtp_queue`
    // has strict priority during `stepBatch`'s 12 Dense + idle MoE GPU overlap windows!).
    if (eng.cfg.enable_promotion and eng.num_slabs > 0) {
        if (eng.cfg.async_promotion) {
            _ = try eng.cache.pollAsync();
        } else {
            for (promote_queue[0..promote_len]) |item| {
                _ = try eng.promoteExpert(item.slot, item.eid);
            }
        }
    }
    eng.syncSlabTelemetry();
    return out;
}

/// Runs a complete lossless MTP-3 speculative decode loop starting from an
/// already-prefilled prompt (`cur_pos` = last verified target pos, `base_tok` =
/// verified next token to emit & feed at `cur_pos + 1`, with verified `target_h[cur_pos]`
/// sitting in `eng.d_target_h[0]` and MTP KV populated for `0 .. cur_pos - 1`).
///
/// Pass `depth = 1..3` for fixed draft depth, or `depth = 0` for adaptive MTP depth
/// (`K in {1, 2, 3}` driven by exact drafter `top1 - top2` logit confidence margin!).
pub fn decodeMtpLoop(
    eng: *NemoChonkEngine,
    gpa: Allocator,
    start_pos: u32,
    first_tok: u32,
    n_gen: u32,
    depth: u32,
    eos_id: u32,
    out_tokens: *std.ArrayList(u32),
) engine_mod.Error!MtpGenStats {
    std.debug.assert(depth <= 3);
    const adaptive = (depth == 0);
    var stats = MtpGenStats{};
    var cur_pos = start_pos;
    var base_tok = first_tok;

    // Emit the already-verified `first_tok` (predicted from the last prompt token)
    try out_tokens.append(gpa, base_tok);
    stats.tokens_emitted += 1;
    if (stats.tokens_emitted >= n_gen or base_tok == eos_id) return stats;

    // Bootstrap Draft 1 at MTP pos = `cur_pos` using `(base_tok, d_target_h[0])`
    var t_d0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    var d1_res = try mtpStepBatchWithMargin(eng, &.{base_tok}, eng.d_target_h, cur_pos, true, false);
    var t_d1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
    stats.draft_ns += (t_d1 - t_d0);
    var mtp_h1_ptr: DevicePtr = eng.d_mtp_h_out;

    while (stats.tokens_emitted < n_gen) {
        const rem = n_gen - stats.tokens_emitted;
        const max_k: usize = @intCast(@min(if (adaptive) @as(u32, 3) else depth, rem -| 1));

        // Build draft chain `drafts[0..k_draft]` (Draft 1 `d1_res` is already computed!)
        var drafts: [3]u32 = .{ d1_res.token, 0, 0 };
        var margins: [3]f32 = .{ d1_res.margin, 0.0, 0.0 };
        var k_draft: usize = 1;
        if (max_k >= 2) {
            const want_d2 = !adaptive or (d1_res.margin >= eng.cfg.adaptive_mtp.tau1);
            if (want_d2) {
                t_d0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                const d2_res = try mtpStepBatchWithMargin(eng, &.{drafts[0]}, mtp_h1_ptr, cur_pos + 1, true, false);
                drafts[1] = d2_res.token;
                margins[1] = d2_res.margin;
                k_draft = 2;
                const want_d3 = max_k >= 3 and (!adaptive or
                    (d1_res.margin >= eng.cfg.adaptive_mtp.tau2_a and d2_res.margin >= eng.cfg.adaptive_mtp.tau2_b));
                if (want_d3) {
                    const d3_res = try mtpStepBatchWithMargin(eng, &.{drafts[1]}, eng.d_mtp_h_out, cur_pos + 2, true, false);
                    drafts[2] = d3_res.token;
                    margins[2] = d3_res.margin;
                    k_draft = 3;
                }
                t_d1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
                stats.draft_ns += (t_d1 - t_d0);
            }
        }
        if (max_k == 0) k_draft = 0;

        switch (k_draft) {
            1 => stats.rounds_k1 += 1,
            2 => stats.rounds_k2 += 1,
            3 => stats.rounds_k3 += 1,
            else => {},
        }

        // Target verify `W = 1 + k_draft` tokens: `[base_tok, drafts[0..k_draft]]` at `cur_pos + 1`
        var verify_toks: [max_batch]u32 = undefined;
        verify_toks[0] = base_tok;
        for (0..k_draft) |i| verify_toks[1 + i] = drafts[i];
        const w = 1 + k_draft;

        const t_v0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        const vres = try stepBatch(eng, verify_toks[0..w], cur_pos + 1);
        const t_v1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        stats.verify_ns += (t_v1 - t_v0);
        stats.verify_rounds += 1;
        stats.drafts_proposed += @intCast(k_draft);
        stats.hot_experts += vres.hot_experts;
        stats.cold_experts += vres.cold_experts;
        stats.promoted += vres.promoted;
        stats.cpu_wait_us += vres.cpu_wait_us;

        // Greedy exact verification: count matching prefix `acc in 0..k_draft`
        var acc: usize = 0;
        while (acc < k_draft and vres.preds[acc] == drafts[acc]) : (acc += 1) {}
        stats.drafts_accepted += @intCast(acc);

        // Record empirical margin vs acceptance telemetry
        if (k_draft >= 1) {
            const b0 = marginBin(margins[0]);
            stats.d1_margin_prop[b0] += 1;
            if (acc >= 1) stats.d1_margin_acc[b0] += 1;
        }
        if (k_draft >= 2) {
            const b1 = marginBin(margins[1]);
            stats.d2_margin_prop[b1] += 1;
            if (acc >= 2) stats.d2_margin_acc[b1] += 1;
        }
        if (k_draft >= 3) {
            const b2 = marginBin(margins[2]);
            stats.d3_margin_prop[b2] += 1;
            if (acc >= 3) stats.d3_margin_acc[b2] += 1;
        }

        // Exact GDP rollback if any draft was rejected
        if (acc < k_draft) {
            try rollbackGdp(eng, @intCast(acc));
        }

        // Emit `acc` accepted drafts + 1 bonus target token `vres.preds[acc]`!
        var catchup_toks: [max_batch]u32 = undefined;
        var hit_eos = false;
        for (0..acc) |i| {
            catchup_toks[i] = drafts[i];
            if (stats.tokens_emitted < n_gen) {
                try out_tokens.append(gpa, drafts[i]);
                stats.tokens_emitted += 1;
                if (drafts[i] == eos_id) {
                    hit_eos = true;
                    break;
                }
            }
        }
        const bonus = vres.preds[acc];
        catchup_toks[acc] = bonus;
        if (!hit_eos and stats.tokens_emitted < n_gen) {
            try out_tokens.append(gpa, bonus);
            stats.tokens_emitted += 1;
            if (bonus == eos_id) hit_eos = true;
        }
        if (hit_eos or stats.tokens_emitted >= n_gen) break;

        // Fused MTP KV catch-up + next Draft 1 in ONE single batched 1-layer pass!
        t_d0 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        d1_res = try mtpStepBatchWithMargin(eng, catchup_toks[0 .. acc + 1], eng.d_target_h, cur_pos + 1, true, false);
        t_d1 = std.Io.Clock.awake.now(eng.io).nanoseconds;
        stats.draft_ns += (t_d1 - t_d0);

        // `d_mtp_h_out[acc]` holds the hidden state for `d1`; point Draft 2 directly at it (0 copies, 0 sync)!
        mtp_h1_ptr = eng.d_mtp_h_out + acc * dim * 4;

        cur_pos += @intCast(acc + 1);
        base_tok = bonus;
    }

    return stats;
}

/// Prefills `prompt_ids` through both the 40-block target model (in chunks of up
/// to `4` tokens via `stepBatch`) AND the 1-layer MTP KV cache (`0 .. P-2`),
/// warm-starting the W-TinyLFU expert cache from the prompt's weighted router
/// histogram before decode token 0, leaving `eng.d_target_h[0]` holding
/// `target_h[P-1]` and returning `pred[P-1]`!
pub fn prefillForMtp(eng: *NemoChonkEngine, gpa: Allocator, prompt_ids: []const u32) engine_mod.Error!u32 {
    std.debug.assert(prompt_ids.len >= 1);
    const p_len = prompt_ids.len;
    // Save all prompt target hidden states on host (small: P * 12 KiB) to feed MTP KV cleanly
    const saved_h = try gpa.alloc(f32, p_len * dim);
    defer gpa.free(saved_h);

    const do_warm = eng.cfg.enable_promotion and eng.num_slabs > 0;
    if (do_warm) eng.cache.policy.beginPrefillHistogram();

    var last_pred: u32 = 0;
    var pos: usize = 0;
    while (pos < p_len) {
        const chunk = @min(max_batch, p_len - pos);
        const vr = try stepBatchInternal(eng, prompt_ids[pos .. pos + chunk], @intCast(pos), do_warm, null);
        last_pred = vr.preds[chunk - 1];
        const nbytes = chunk * dim * 4;
        try cuda.memory.copyDtoHAsync(eng.host_xfer[0..nbytes], eng.d_target_h, eng.stream);
        try eng.stream.synchronize();
        @memcpy(std.mem.sliceAsBytes(saved_h[pos * dim .. (pos + chunk) * dim]), eng.host_xfer[0..nbytes]);
        pos += chunk;
    }

    // Populate MTP KV cache for positions `0 .. p_len - 2`: `(prompt_ids[t+1], saved_h[t])`
    var mp: usize = 0;
    while (mp + 1 < p_len) {
        const chunk = @min(max_batch, (p_len - 1) - mp);
        const nbytes = chunk * dim * 4;
        @memcpy(eng.host_xfer[0..nbytes], std.mem.sliceAsBytes(saved_h[mp * dim .. (mp + chunk) * dim]));
        try cuda.memory.copyHtoDAsync(eng.d_target_h, eng.host_xfer[0..nbytes], eng.stream);
        _ = try mtpStepBatchWithMargin(eng, prompt_ids[mp + 1 .. mp + 1 + chunk], eng.d_target_h, @intCast(mp), false, do_warm);
        mp += chunk;
    }

    // Prefill warm-start: bulk-promote top domain experts before decode token 0!
    if (do_warm) {
        const warm_cap: u32 = if (eng.cfg.max_promote_per_token == 0) 0 else @max(eng.cfg.max_promote_per_token * 4, 1024);
        _ = try eng.cache.warmStartFromPrefill(&eng.ckpt, eng.stream, warm_cap, true);
        eng.syncSlabTelemetry();
    }

    // Leave `saved_h[p_len - 1]` in `eng.d_target_h[0]` ready for `decodeMtpLoop`!
    @memcpy(eng.host_xfer[0 .. dim * 4], std.mem.sliceAsBytes(saved_h[(p_len - 1) * dim .. p_len * dim]));
    try cuda.memory.copyHtoDAsync(eng.d_target_h, eng.host_xfer[0 .. dim * 4], eng.stream);
    try eng.stream.synchronize();
    return last_pred;
}
