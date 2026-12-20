//! GPU A/B evaluation harness for **NemoChonk-Nano-95B-A7B** multi-slot decode
//! (`B = 2` and `B = 4` concurrent unrelated agentic sessions) vs sequential
//! `max_slots = 1` + Adaptive MTP (`#133` Track 2).
//!
//! Methodology (eliminating both cold-page-cache and interleaved-context artifacts):
//! 1. Warm up OS page cache + W-TinyLFU hot slabs across 4 distinct warmup prompts.
//! 2. Measure **Baseline A** (`Seq B=1 + Adaptive MTP`, `128` tok/agent) across 4
//!    unrelated agentic prompts (prose, code, math, sys) in alternating `A1` / `A2`
//!    passes.
//! 3. Capture **exact coherent `router_ids[28][10]`** from 4 independent single-stream
//!    trajectories (`64` steps each) so we compute the true, uncorrupted multi-agent
//!    expert union (`uniq_hot`, `uniq_cold`, `hot %`) for `B=1`, `B=2`, `B=4` without
//!    interleaved-context router collapse.
//! 4. Calibrate `stepBatch` (`B=1, 2, 4`) GPU + CPU AVX2 timing directly on the live
//!    engine (`gpu_ms`, `cpu_wait_ms`, `ms / uniq_cold`), and project realistic `B=2`
//!    and `B=4` throughput using the ground-truth coherent `uniq_cold` counts (still
//!    an optimistic upper bound: `0 MiB` subtracted for extra per-slot GDP/KV VRAM!).
//!
//! Exit criterion (`#133`): GO on full multi-slot `ContinuousScheduler` ONLY if
//! batched `B = 2..4` aggregate decode throughput beats sequential `B = 1` +
//! Adaptive MTP by **`>= 25%`** under **`<= 22 GiB`** VRAM.

const std = @import("std");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");

const default_model_dir =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/" ++
    "snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2";

const max_vram_mib: u64 = 22_000;
const gen_per_agent: u32 = 128;
const trace_steps: u32 = 64;
const num_moe_blocks: usize = nemochonk.engine.num_moe_blocks;
const num_moe_layers_f: f64 = @floatFromInt(num_moe_blocks);

const PromptCase = struct { label: []const u8, text: []const u8 };

const warmup_prompts = [4]PromptCase{
    .{
        .label = "w_prose",
        .text = "Summarize the architectural trade-offs between dense transformers and sparse mixture-of-experts models for local desktop inference:\n\n",
    },
    .{
        .label = "w_code",
        .text = "Implement a compact ring buffer in Zig with push, pop, and capacity helpers using fixed backing storage:\n\n```zig\n",
    },
    .{
        .label = "w_math",
        .text = "Derive the closed-form formula for the sum of the first n squares and verify it for n = 4:\n\n",
    },
    .{
        .label = "w_sys",
        .text = "Explain how Linux virtual memory page cache, mmap, and hugepages interact with large read-only model checkpoints:\n\n",
    },
};

const agent_prompts = [4]PromptCase{
    .{
        .label = "prose",
        .text = "Explain clearly how speculative decoding accelerates large language model inference on memory-bandwidth-bound GPUs without changing the output distribution:\n\n",
    },
    .{
        .label = "code",
        .text = "Write a concise, idiomatic Zig function that computes an in-place iterative quicksort over a slice of i32 values without recursion:\n\n```zig\n",
    },
    .{
        .label = "math",
        .text = "Prove by mathematical induction that for every integer n >= 1, the sum of the first n odd positive integers equals n^2, and explain the geometric interpretation:\n\n",
    },
    .{
        .label = "sys",
        .text = "Compare Linux io_uring submission and completion ring queues against epoll for high-throughput NVMe storage and TCP socket servers:\n\n",
    },
};

fn queryUsedVramMiB() !u64 {
    const mem = try cuda.memInfo();
    return (mem.total - mem.free) >> 20;
}

const SeqSummary = struct {
    agg_tps: f64,
    hit_pct: f64,
    cpu_wait_ms_rd: f64,
    acc_tok_rd: f64,
    vram_mib: u64,
};

fn runSequentialMtpPass(
    eng: *nemochonk.NemoChonkEngine,
    gpa: std.mem.Allocator,
    io: std.Io,
    eos_id: u32,
    prompt_ids: *const [4][]u32,
    tag: []const u8,
    save_trajs: ?*[4]std.ArrayList(u32),
    out: *std.Io.Writer,
) !SeqSummary {
    var seq_total_toks: u64 = 0;
    var seq_total_ns: i128 = 0;
    var seq_hot: u64 = 0;
    var seq_cold: u64 = 0;
    var seq_cpu_wait_us: u64 = 0;
    var seq_rounds: u64 = 0;

    for (agent_prompts, 0..) |p, i| {
        try eng.resetState();
        const first_tok = try nemochonk.mtp.prefillForMtp(eng, gpa, prompt_ids[i]);
        var scratch: std.ArrayList(u32) = .empty;
        defer scratch.deinit(gpa);
        const dst = if (save_trajs) |arr| &arr[i] else &scratch;
        dst.clearRetainingCapacity();

        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        const st = try nemochonk.mtp.decodeMtpLoop(
            eng,
            gpa,
            @intCast(prompt_ids[i].len - 1),
            first_tok,
            gen_per_agent,
            0,
            eos_id,
            dst,
        );
        const t1 = std.Io.Clock.awake.now(io).nanoseconds;
        const dec_toks = st.tokens_emitted -| 1;
        const dt_ns = @max(@as(i128, 1), t1 - t0);
        const tps = @as(f64, @floatFromInt(dec_toks)) * 1.0e9 / @as(f64, @floatFromInt(dt_ns));
        const ht = st.hot_experts + st.cold_experts;
        const hit_pct = if (ht > 0) @as(f64, @floatFromInt(st.hot_experts)) * 100.0 / @as(f64, @floatFromInt(ht)) else 0.0;

        seq_total_toks += dec_toks;
        seq_total_ns += dt_ns;
        seq_hot += st.hot_experts;
        seq_cold += st.cold_experts;
        seq_cpu_wait_us += st.cpu_wait_us;
        seq_rounds += st.verify_rounds;

        try out.print(
            "  [{s} {s: <5}] tok={d:3} | {d:6.2} tok/s | acc={d:.2} tok/rd | hot={d:.1}% | cpu_wait={d:.2} ms/rd\n",
            .{
                tag,
                p.label,
                dec_toks,
                tps,
                @as(f64, @floatFromInt(dec_toks)) / @as(f64, @floatFromInt(@max(st.verify_rounds, 1))),
                hit_pct,
                @as(f64, @floatFromInt(st.cpu_wait_us)) / (@as(f64, @floatFromInt(@max(st.verify_rounds, 1))) * 1000.0),
            },
        );
        try out.flush();
    }

    const agg_tps = @as(f64, @floatFromInt(seq_total_toks)) * 1.0e9 / @as(f64, @floatFromInt(seq_total_ns));
    const hit_pct = @as(f64, @floatFromInt(seq_hot)) * 100.0 / @as(f64, @floatFromInt(@max(seq_hot + seq_cold, 1)));
    const cpu_wait_ms_rd = @as(f64, @floatFromInt(seq_cpu_wait_us)) / (@as(f64, @floatFromInt(@max(seq_rounds, 1))) * 1000.0);
    const acc_tok_rd = @as(f64, @floatFromInt(seq_total_toks)) / @as(f64, @floatFromInt(@max(seq_rounds, 1)));
    const vram_mib = try queryUsedVramMiB();

    try out.print(
        "[{s}: Seq B=1 + Adaptive MTP] agg={d:6.2} tok/s | acc={d:.2} tok/rd | hot={d:.1}% | cpu_wait={d:.2} ms/rd | VRAM={d} MiB\n",
        .{ tag, agg_tps, acc_tok_rd, hit_pct, cpu_wait_ms_rd, vram_mib },
    );
    try out.flush();
    return .{
        .agg_tps = agg_tps,
        .hit_pct = hit_pct,
        .cpu_wait_ms_rd = cpu_wait_ms_rd,
        .acc_tok_rd = acc_tok_rd,
        .vram_mib = vram_mib,
    };
}

test "NemoChonk-Nano-95B-A7B Track 2 multi-slot B=2..4 vs sequential Adaptive MTP A/B (#133)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const f_check = std.Io.Dir.cwd().openFile(io, default_model_dir ++ "/params.json", .{ .mode = .read_only }) catch {
        return error.SkipZigTest;
    };
    f_check.close(io);

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch {};

    var tok = try tokenizer.tekken.TekkenTokenizer.loadFile(gpa, io, default_model_dir ++ "/tekken.json");
    defer tok.deinit();

    var eng = try nemochonk.NemoChonkEngine.init(gpa, io, default_model_dir, .{
        .vram_ceiling_bytes = max_vram_mib * (1 << 20),
        .max_ctx = 16_384,
        .initial_kv_cap = 16_384,
        .hot_expert_budget_mib = 15_000,
        .cold_policy = .max,
        .enable_promotion = true,
        .async_promotion = true,
        .mtp_pin_slabs = 160,
        .drafter_hot_only = true,
    });
    defer eng.deinit();

    var stderr_buf: [4096]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writer(io, &stderr_buf);
    const out = &stderr_w.interface;

    const vram_init = try queryUsedVramMiB();
    try out.print("\n[multislot-133] Loaded NemoChonk-95B | hot_slabs={d} | VRAM={d} MiB\n", .{ eng.num_slabs, vram_init });
    try out.flush();
    try std.testing.expect(vram_init <= max_vram_mib);

    var warm_ids: [4][]u32 = undefined;
    for (warmup_prompts, 0..) |p, i| warm_ids[i] = try tok.encode(gpa, p.text, true);
    defer for (warm_ids) |ids| gpa.free(ids);

    var prompt_ids: [4][]u32 = undefined;
    for (agent_prompts, 0..) |p, i| prompt_ids[i] = try tok.encode(gpa, p.text, true);
    defer for (prompt_ids) |ids| gpa.free(ids);

    // 1. Warm up OS page cache + W-TinyLFU slabs across 4 diverse prompts.
    for (warm_ids) |ids| {
        try eng.resetState();
        const f0 = try nemochonk.mtp.prefillForMtp(&eng, gpa, ids);
        var warm_out: std.ArrayList(u32) = .empty;
        defer warm_out.deinit(gpa);
        _ = try nemochonk.mtp.decodeMtpLoop(&eng, gpa, @intCast(ids.len - 1), f0, 64, 0, tok.eos_id, &warm_out);
        try eng.cache.drainAsync();
    }
    try out.print(
        "[multislot-133] Warmup complete | filled_slabs={d}/{d} (backbone={d}, mtp={d}) | VRAM={d} MiB\n",
        .{
            eng.cache.policy.filledSlabs(),
            eng.num_slabs,
            eng.cache.policy.filled_backbone,
            eng.cache.policy.filled_mtp,
            try queryUsedVramMiB(),
        },
    );
    try out.flush();

    var gen_trajs: [4]std.ArrayList(u32) = @splat(.empty);
    defer for (&gen_trajs) |*g| g.deinit(gpa);

    // 2. Baseline A1 (Seq B=1 + Adaptive MTP, 128 tok/agent).
    const seq_a1 = try runSequentialMtpPass(&eng, gpa, io, tok.eos_id, &prompt_ids, "Seq-A1", &gen_trajs, out);

    // 3. Capture ground-truth coherent router_ids[28][10] for all 4 independent agents (64 steps each).
    const TraceLayer = [num_moe_blocks][10]u32;
    const traces = try gpa.alloc([trace_steps]TraceLayer, 4);
    defer gpa.free(traces);
    for (0..4) |ai| {
        try eng.resetState();
        const f_tok = try nemochonk.prefill.prefillBatched(&eng, prompt_ids[ai], 0, .{
            .chunk_size = 256,
            .populate_mtp = false,
            .compute_last_logits = true,
        });
        var cur_tok = f_tok.next_token;
        var pos: u32 = @intCast(prompt_ids[ai].len);
        for (0..trace_steps) |s| {
            var cap = nemochonk.Capture{};
            const st = try eng.stepToken(cur_tok, pos, &cap);
            traces[ai][s] = cap.router_ids;
            cur_tok = st.next_token;
            pos += 1;
        }
        try eng.cache.drainAsync();
    }

    // Analyze exact coherent multi-agent expert union for B=1, B=2, B=4 against current W-TinyLFU residency.
    const batches = [_]u32{ 1, 2, 4 };
    var coh_uniq_hot: [3]f64 = @splat(0.0);
    var coh_uniq_cold: [3]f64 = @splat(0.0);
    var coh_hit_pct: [3]f64 = @splat(0.0);
    for (batches, 0..) |batch_b, idx| {
        var u_hot: u64 = 0;
        var u_cold: u64 = 0;
        var slot_hot: u64 = 0;
        var slot_cold: u64 = 0;
        for (0..trace_steps) |s| {
            for (0..num_moe_blocks) |L| {
                var seen: [512]bool = @splat(false);
                for (0..batch_b) |bi| {
                    for (traces[bi][s][L]) |eid_u32| {
                        const eid: u16 = @intCast(eid_u32);
                        const is_hot = eng.cache.policy.slab_map[L][eid] != nemochonk.expert_cache.cold_sentinel;
                        if (is_hot) slot_hot += 1 else slot_cold += 1;
                        if (!seen[eid]) {
                            seen[eid] = true;
                            if (is_hot) u_hot += 1 else u_cold += 1;
                        }
                    }
                }
            }
        }
        const denom: f64 = @as(f64, @floatFromInt(trace_steps)) * num_moe_layers_f;
        coh_uniq_hot[idx] = @as(f64, @floatFromInt(u_hot)) / denom;
        coh_uniq_cold[idx] = @as(f64, @floatFromInt(u_cold)) / denom;
        coh_hit_pct[idx] = @as(f64, @floatFromInt(slot_hot)) * 100.0 / @as(f64, @floatFromInt(@max(slot_hot + slot_cold, 1)));
        try out.print(
            "[Coherent Trace B={d}] slot_hot={d:.1}% | true uniq/L: hot={d:.2}, cold={d:.2} (total={d:.2}/{d})\n",
            .{ batch_b, coh_hit_pct[idx], coh_uniq_hot[idx], coh_uniq_cold[idx], coh_uniq_hot[idx] + coh_uniq_cold[idx], batch_b * 10 },
        );
        try out.flush();
    }

    // 4. Calibrate real `stepBatch` GPU + CPU AVX2 timing at B=1, B=2, B=4.
    var meas_gpu_ms: [3]f64 = @splat(0.0);
    var meas_ms_per_cold: [3]f64 = @splat(0.0);
    var meas_agg_tps: [3]f64 = @splat(0.0);
    for (batches, 0..) |batch_b, idx| {
        try eng.resetState();
        var seed_toks: std.ArrayList(u32) = .empty;
        defer seed_toks.deinit(gpa);
        for (0..batch_b) |bi| try seed_toks.appendSlice(gpa, prompt_ids[bi]);
        _ = try nemochonk.prefill.prefillBatched(&eng, seed_toks.items, 0, .{
            .chunk_size = 256,
            .populate_mtp = false,
            .compute_last_logits = false,
        });

        var cur_pos: u32 = @intCast(seed_toks.items.len);
        const steps: u32 = trace_steps;
        var tot_hot: u64 = 0;
        var tot_cold: u64 = 0;
        var tot_uniq_hot: u64 = 0;
        var tot_uniq_cold: u64 = 0;
        var tot_cpu_us: u64 = 0;

        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        for (0..steps) |s| {
            var batch_toks: [4]u32 = undefined;
            for (0..batch_b) |bi| {
                const traj = gen_trajs[bi].items;
                batch_toks[bi] = traj[s % traj.len];
            }
            const vr = try nemochonk.mtp.stepBatch(&eng, batch_toks[0..batch_b], cur_pos);
            cur_pos += batch_b;
            tot_hot += vr.hot_experts;
            tot_cold += vr.cold_experts;
            tot_uniq_hot += vr.uniq_hot;
            tot_uniq_cold += vr.uniq_cold;
            tot_cpu_us += vr.cpu_wait_us;
        }
        const t1 = std.Io.Clock.awake.now(io).nanoseconds;
        const dt_ns = @max(@as(i128, 1), t1 - t0);
        const step_ms = @as(f64, @floatFromInt(dt_ns)) / (@as(f64, @floatFromInt(steps)) * 1.0e6);
        const cpu_ms = @as(f64, @floatFromInt(tot_cpu_us)) / (@as(f64, @floatFromInt(steps)) * 1000.0);
        const layers_tot: f64 = @as(f64, @floatFromInt(steps)) * num_moe_layers_f;
        const u_cold_l = @as(f64, @floatFromInt(tot_uniq_cold)) / layers_tot;
        meas_gpu_ms[idx] = @max(0.0, step_ms - cpu_ms);
        meas_ms_per_cold[idx] = if (u_cold_l > 0.1) cpu_ms / u_cold_l else 0.0;
        meas_agg_tps[idx] = @as(f64, @floatFromInt(batch_b)) * 1000.0 / step_ms;

        const vram_now = try queryUsedVramMiB();
        try out.print(
            "[Calib stepBatch B={d}] step={d:5.2} ms (gpu={d:5.2} + cpu_wait={d:5.2}) | uniq/L hot={d:.2} cold={d:.2} | " ++
                "cpu={d:.2} ms/coldL | raw={d:6.2} tok/s | VRAM={d} MiB\n",
            .{
                batch_b,
                step_ms,
                meas_gpu_ms[idx],
                cpu_ms,
                @as(f64, @floatFromInt(tot_uniq_hot)) / layers_tot,
                u_cold_l,
                meas_ms_per_cold[idx],
                meas_agg_tps[idx],
                vram_now,
            },
        );
        try out.flush();
        try std.testing.expect(vram_now <= max_vram_mib);
    }

    // 5. Baseline A2 (Seq B=1 + Adaptive MTP, 128 tok/agent) to confirm zero drift.
    const seq_a2 = try runSequentialMtpPass(&eng, gpa, io, tok.eos_id, &prompt_ids, "Seq-A2", null, out);
    const seq_mean = 0.5 * (seq_a1.agg_tps + seq_a2.agg_tps);

    // Project realistic coherent B=2 and B=4 using ground-truth coherent uniq_cold * calibrated cpu_ms/coldL + gpu_ms.
    // Still an optimistic upper bound (0 MiB subtracted for extra per-slot GDP/KV VRAM!).
    try out.print("\n[VERDICT #133] Baseline Seq+MTP mean={d:.2} tok/s (A1={d:.2}, A2={d:.2}) | GO threshold: >= +25.0%\n", .{
        seq_mean, seq_a1.agg_tps, seq_a2.agg_tps,
    });
    for (batches, 0..) |batch_b, idx| {
        const proj_step_ms = meas_gpu_ms[idx] + coh_uniq_cold[idx] * meas_ms_per_cold[idx];
        const proj_agg_tps = @as(f64, @floatFromInt(batch_b)) * 1000.0 / proj_step_ms;
        const proj_slot_tps = proj_agg_tps / @as(f64, @floatFromInt(batch_b));
        const delta_pct = (proj_agg_tps - seq_mean) * 100.0 / seq_mean;
        try out.print(
            "  Coherent B={d}: proj_step={d:5.2} ms (gpu={d:5.2} + cpu={d:5.2}) | agg={d:6.2} tok/s ({s}{d:.1}% vs Seq+MTP) | per_slot={d:5.2} tok/s\n",
            .{
                batch_b,
                proj_step_ms,
                meas_gpu_ms[idx],
                coh_uniq_cold[idx] * meas_ms_per_cold[idx],
                proj_agg_tps,
                if (delta_pct >= 0.0) "+" else "",
                delta_pct,
                proj_slot_tps,
            },
        );
    }
    try out.flush();
}
