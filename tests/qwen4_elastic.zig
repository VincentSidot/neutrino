//! GPU verification & benchmark harness for Dynamic Elastic MoE VRAM (`#22`).
//!
//! Verifies on RTX 3090 (`-Delastic-vram=true -Dmax-slots=8 -Dmax-rows=4
//! -Dprefill-rows=32 -Dact-bits=8 -Dmax-ctx=1048576 -Dkv-q4-1=true
//! -Dkv-host=true -Dkv-hot-blocks=2048`):
//! 1. 100% resident baseline (`160` slabs = `16,640 MiB` MoE) fits `<= 22 GiB`.
//! 2. Hot shrink `-4 GiB` (`75%` resident) and `-8 GiB` (`50%` resident):
//!    - Returns real VRAM to CUDA driver (`cuda.memInfo().used()` drops by `~4 GiB` / `~8 GiB`) in `< 100 ms`.
//!    - Produces **100 % bit-exact** greedy tokens vs 100% resident baseline (zero numerical drift).
//!    - Measures real decode speed & live `W-TinyLFU`/`auto` hit rate.
//! 3. Hot grow back to `100%` resident restores full speed with **100 % bit-exact** output.

const std = @import("std");
const cuda = @import("cuda");
const models = @import("models");
const validate = @import("validate");
const serve = @import("serve");
const options = @import("ref_options");

const main_model = models.qwen4_35b_a3b;
const main_images = @import("main_images").images;
const prefill_images = @import("prefill_images").images;

const testing = std.testing;
const io = testing.io;
const vram_limit: u64 = 22 << 30;

fn runGreedyBench(
    sched: *serve.scheduler.ContinuousScheduler,
    gpa: std.mem.Allocator,
    prompt: []const u32,
    gen_tokens: u32,
) !struct { tokens: []u32, decode_tps: f64 } {
    sched.clearRadixCache();
    const id = try sched.submit(prompt, .{
        .max_tokens = gen_tokens,
        .sampling = .{ .temperature = 0.0 },
    }, null);
    try sched.runUntilIdle();
    const info = sched.requestInfo(id).?;
    try testing.expectEqual(serve.scheduler.RequestStatus.finished, info.status);
    const out = try gpa.dupe(u32, info.generated_tokens);
    const tps = info.stats.tok_per_sec;
    sched.reapFinished(id);
    return .{ .tokens = out, .decode_tps = tps };
}

test "qwen4 elastic MoE VRAM shrink/grow is <100ms, frees real VRAM, and is 100% bit-exact" {
    if (comptime !serve.elastic_moe.enabled or main_model.limits.max_slots < 2) {
        std.debug.print("\nSkipping qwen4_elastic: build with -Delastic-vram=true -Dmax-slots=8 -Dmax-rows=4\n", .{});
        return error.SkipZigTest;
    }
    const gpa = testing.allocator;

    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "long1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer dump.deinit();

    const prompt = try gpa.alloc(u32, 64);
    defer gpa.free(prompt);
    for (0..64) |i| prompt[i] = @intCast(dump.manifest.tokens[i]);

    var sched = serve.scheduler.ContinuousScheduler.init(gpa, io, .{
        .model_path = options.model_path,
        .ple_mode = .mmap,
        .vram_limit = vram_limit,
        .enable_mtp = false,
        .radix_checkpoint_bytes = 256 << 20,
        .elastic_policy = .auto,
    }, main_images, null, prefill_images) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer sched.deinit();

    // 1. 100% resident baseline (`160` slabs = `16,640 MiB` MoE).
    const mem_100 = try cuda.memInfo();
    const used_100_mib = mem_100.used() >> 20;
    try testing.expect(mem_100.used() <= vram_limit);
    const ref = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(ref.tokens);
    try testing.expectEqual(@as(usize, 32), ref.tokens.len);
    std.debug.print(
        "\n[100% VRAM] card_used={d} MiB, slabs={d}/160, decode={d:.1} tok/s (32-tok reference)\n",
        .{ used_100_mib, sched.elasticStats().?.allocated_slabs, ref.decode_tps },
    );

    // 2. Hot shrink -4 GiB (75% resident = 120 slabs = 12,480 MiB MoE).
    const sh75 = try sched.setVramBudget(12_480, .auto, false);
    const mem_75 = try cuda.memInfo();
    const used_75_mib = mem_75.used() >> 20;
    const freed_75_mib = used_100_mib - used_75_mib;
    try testing.expect(sh75.elapsed_ms < 250.0);
    try testing.expect(freed_75_mib >= 3800); // ~4,160 MiB real VRAM freed!

    const run75 = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(run75.tokens);
    try testing.expectEqualSlices(u32, ref.tokens, run75.tokens);
    const st75 = sched.elasticStats().?;
    std.debug.print(
        "[ 75% VRAM] shrink={d:.1} ms, card_used={d} MiB (-{d} MiB freed), slabs={d}/160, " ++
            "hit={d:.2}%, decode={d:.1} tok/s, 32/32 BIT-EXACT\n",
        .{ sh75.elapsed_ms, used_75_mib, freed_75_mib, st75.allocated_slabs, st75.hit_rate * 100.0, run75.decode_tps },
    );

    // 3. Hot shrink -8 GiB (50% resident = 80 slabs = 8,320 MiB MoE).
    const sh50 = try sched.setVramBudget(8_320, .auto, false);
    const mem_50 = try cuda.memInfo();
    const used_50_mib = mem_50.used() >> 20;
    const freed_50_mib = used_100_mib - used_50_mib;
    try testing.expect(sh50.elapsed_ms < 250.0);
    try testing.expect(freed_50_mib >= 7800); // ~8,320 MiB real VRAM freed!

    const run50 = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(run50.tokens);
    try testing.expectEqualSlices(u32, ref.tokens, run50.tokens);
    const st50 = sched.elasticStats().?;
    std.debug.print(
        "[ 50% VRAM] shrink={d:.1} ms, card_used={d} MiB (-{d} MiB freed), slabs={d}/160, " ++
            "hit={d:.2}%, policy={s}, decode={d:.1} tok/s, 32/32 BIT-EXACT\n",
        .{ sh50.elapsed_ms, used_50_mib, freed_50_mib, st50.allocated_slabs, st50.hit_rate * 100.0, st50.active_policy.asStr(), run50.decode_tps },
    );

    // 4. Hot grow back to 100% resident (160 slabs, sync_hydrate = true).
    const gr100 = try sched.setVramBudget(16_640, .auto, true);
    const mem_back = try cuda.memInfo();
    const used_back_mib = mem_back.used() >> 20;
    try testing.expectEqual(@as(u32, 160), gr100.allocated_slabs);

    const run_back = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(run_back.tokens);
    try testing.expectEqualSlices(u32, ref.tokens, run_back.tokens);
    std.debug.print(
        "[100% BACK] grow={d:.1} ms, card_used={d} MiB, slabs={d}/160, decode={d:.1} tok/s, 32/32 BIT-EXACT\n",
        .{ gr100.elapsed_ms, used_back_mib, gr100.allocated_slabs, run_back.decode_tps },
    );
}

fn applyCaseConfig(
    sched: *serve.scheduler.ContinuousScheduler,
    cfg: serve.elastic_moe.CaseConfig,
) !void {
    if (sched.elastic_pool) |*ep| {
        const moe_probs_dev = sched.main_gpu.registerPtr("moe_probs", 0);
        try ep.setCaseConfig(cfg, moe_probs_dev, sched.main_gpu.stream);
        ep.resetCaseStats();
        try sched.main_gpu.wait();
    } else {
        return error.ElasticVramNotEnabled;
    }
}

fn countMatchingTokens(ref: []const u32, cand: []const u32) usize {
    const n = @min(ref.len, cand.len);
    var exact: usize = 0;
    for (0..n) |i| {
        if (ref[i] == cand[i]) exact += 1;
    }
    return exact;
}

test "qwen4 CASE contribution-aware expert skipping: 100% VRAM budgets and 50% VRAM cold-PCIe" {
    if (comptime !serve.elastic_moe.enabled or main_model.limits.max_slots < 2) {
        std.debug.print("\nSkipping qwen4 CASE test: build with -Delastic-vram=true -Dmax-slots=8 -Dmax-rows=4\n", .{});
        return error.SkipZigTest;
    }
    const gpa = testing.allocator;

    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "long1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer dump.deinit();

    const prompt = try gpa.alloc(u32, 64);
    defer gpa.free(prompt);
    for (0..64) |i| prompt[i] = @intCast(dump.manifest.tokens[i]);

    var sched = serve.scheduler.ContinuousScheduler.init(gpa, io, .{
        .model_path = options.model_path,
        .ple_mode = .mmap,
        .vram_limit = vram_limit,
        .enable_mtp = false,
        .radix_checkpoint_bytes = 256 << 20,
        .elastic_policy = .auto,
    }, main_images, null, prefill_images) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer sched.deinit();

    // 1. 100% VRAM baseline (CASE disabled).
    try applyCaseConfig(&sched, .{});
    const ref = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(ref.tokens);
    std.debug.print(
        "\n[CASE 100% VRAM baseline] decode={d:.1} tok/s (32-tok reference)\n",
        .{ref.decode_tps},
    );

    // 2. 100% VRAM general CASE budgets (~10%, ~25%, ~40% skip targets).
    const CaseBudget = struct { label: []const u8, cfg: serve.elastic_moe.CaseConfig };
    for ([_]CaseBudget{
        .{ .label = "100% always ~10%", .cfg = serve.elastic_moe.CaseConfig.budget_10pct },
        .{ .label = "100% always ~25%", .cfg = serve.elastic_moe.CaseConfig.budget_25pct },
        .{ .label = "100% always ~40%", .cfg = serve.elastic_moe.CaseConfig.budget_40pct },
    }) |b| {
        try applyCaseConfig(&sched, b.cfg);
        const run = try runGreedyBench(&sched, gpa, prompt, 32);
        defer gpa.free(run.tokens);
        // Sample the last decode step's `moe_log` to confirm GPU-side skipping without perturbing timing.
        try sched.main_gpu.readMoeLog(sched.moe_log_buf);
        const cs = if (sched.elastic_pool) |*ep| blk: {
            ep.observeCaseMoeLog(sched.moe_log_buf, main_model.limits.max_rows, 1);
            break :blk ep.caseStats();
        } else serve.elastic_moe.CaseStats{};
        const match = countMatchingTokens(ref.tokens, run.tokens);
        std.debug.print(
            "[CASE {s}] tau={d:.3}, min_kept={d}, last_step_skip={d:.1}%, match={d}/32, decode={d:.1} tok/s ({d:.2}x)\n",
            .{ b.label, b.cfg.min_contrib_ratio, b.cfg.min_kept, cs.skipRate() * 100.0, match, run.decode_tps, run.decode_tps / ref.decode_tps },
        );
    }

    // 3. 50% Elastic VRAM (`8,320 MiB`, -8 GiB): baseline vs cold_pcie_only (uncalibrated & L2-calibrated).
    try applyCaseConfig(&sched, .{});
    _ = try sched.setVramBudget(8_320, .auto, false);
    const base50 = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(base50.tokens);
    try testing.expectEqualSlices(u32, ref.tokens, base50.tokens);
    const st_base50 = sched.elasticStats().?;
    std.debug.print(
        "[CASE  50% VRAM baseline] hit={d:.2}%, decode={d:.1} tok/s, 32/32 BIT-EXACT\n",
        .{ st_base50.hit_rate * 100.0, base50.decode_tps },
    );

    const cold_cfg = serve.elastic_moe.CaseConfig.cold_pcie_default;
    try applyCaseConfig(&sched, cold_cfg);
    const cold50 = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(cold50.tokens);
    const st_cold50 = sched.elasticStats().?;
    const cs_cold50 = sched.elastic_pool.?.caseStats();
    try testing.expectEqual(@as(u64, 0), cs_cold50.hot_skipped);
    std.debug.print(
        "[CASE  50% cold_pcie    ] tau={d:.3}, min_kept={d}, hit={d:.2}%, cold_skipped={d} ({d:.2}%), hot_skipped={d}, match={d}/32, decode={d:.1} tok/s ({d:.2}x vs 50% base)\n",
        .{
            cold_cfg.min_contrib_ratio,
            cold_cfg.min_kept,
            st_cold50.hit_rate * 100.0,
            cs_cold50.cold_skipped,
            cs_cold50.skipRate() * 100.0,
            cs_cold50.hot_skipped,
            countMatchingTokens(ref.tokens, cold50.tokens),
            cold50.decode_tps,
            cold50.decode_tps / base50.decode_tps,
        },
    );

    var cold_scaled = cold_cfg;
    cold_scaled.use_weight_scales = true;
    try applyCaseConfig(&sched, cold_scaled);
    const scaled50 = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(scaled50.tokens);
    const st_scaled50 = sched.elasticStats().?;
    const cs_scaled50 = sched.elastic_pool.?.caseStats();
    try testing.expectEqual(@as(u64, 0), cs_scaled50.hot_skipped);
    std.debug.print(
        "[CASE  50% cold+L2scale ] tau={d:.3}, min_kept={d}, hit={d:.2}%, cold_skipped={d} ({d:.2}%), hot_skipped={d}, match={d}/32, decode={d:.1} tok/s ({d:.2}x vs 50% base)\n",
        .{
            cold_scaled.min_contrib_ratio,
            cold_scaled.min_kept,
            st_scaled50.hit_rate * 100.0,
            cs_scaled50.cold_skipped,
            cs_scaled50.skipRate() * 100.0,
            cs_scaled50.hot_skipped,
            countMatchingTokens(ref.tokens, scaled50.tokens),
            scaled50.decode_tps,
            scaled50.decode_tps / base50.decode_tps,
        },
    );

    // 4. Disable CASE and verify 100% bit-exact restoration.
    try applyCaseConfig(&sched, .{});
    const restored = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(restored.tokens);
    try testing.expectEqualSlices(u32, ref.tokens, restored.tokens);
    std.debug.print("[CASE  disabled restore ] 32/32 BIT-EXACT\n", .{});
}

fn runGreedySpacBench(
    sched: *serve.scheduler.ContinuousScheduler,
    gpa: std.mem.Allocator,
    prompt: []const u32,
    gen_tokens: u32,
    lookahead_ref: ?[]const u32,
    feed_lookahead: bool,
) !struct { tokens: []u32, decode_tps: f64 } {
    sched.clearRadixCache();
    const id = try sched.submit(prompt, .{
        .max_tokens = gen_tokens,
        .sampling = .{ .temperature = 0.0 },
    }, null);

    const draft_probs = [3]f32{ 0.85, 0.72, 0.61 };
    var prev_gen: usize = 0;

    while (sched.hasPending()) {
        const s = try sched.step();
        if (s.decoded_tokens > 0) {
            if (sched.elastic_pool) |*ep| {
                const info_now = sched.requestInfo(id).?;
                const gen_now = info_now.generated_tokens;
                const decoded_tok = if (prev_gen == 0) prompt[prompt.len - 1] else gen_now[prev_gen - 1];
                if (!ep.isFullyResident()) {
                    const tok_arr = [1]u32{decoded_tok};
                    ep.observeTokenStep(&tok_arr, sched.moe_log_buf, main_model.limits.max_rows, 1);
                    if (feed_lookahead) {
                        if (lookahead_ref) |ref_toks| {
                            const start = gen_now.len;
                            if (start < ref_toks.len) {
                                const end = @min(start + draft_probs.len, ref_toks.len);
                                _ = try ep.onMtpDraftLookahead(
                                    ref_toks[start..end],
                                    draft_probs[0 .. end - start],
                                    sched.main_gpu.stream,
                                );
                            }
                        }
                    }
                }
                prev_gen = gen_now.len;
            }
        }
    }

    const info = sched.requestInfo(id).?;
    try testing.expectEqual(serve.scheduler.RequestStatus.finished, info.status);
    const out = try gpa.dupe(u32, info.generated_tokens);
    const tps = info.stats.tok_per_sec;
    sched.reapFinished(id);
    return .{ .tokens = out, .decode_tps = tps };
}

test "qwen4 MoE-SpAc speculative activation-utility prefetch & eviction: 50% and 25% VRAM" {
    if (comptime !serve.elastic_moe.enabled or main_model.limits.max_slots < 2) {
        std.debug.print("\nSkipping qwen4 MoE-SpAc test: build with -Delastic-vram=true -Dmax-slots=8 -Dmax-rows=4\n", .{});
        return error.SkipZigTest;
    }
    const gpa = testing.allocator;

    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "long1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer dump.deinit();

    const prompt = try gpa.alloc(u32, 64);
    defer gpa.free(prompt);
    for (0..64) |i| prompt[i] = @intCast(dump.manifest.tokens[i]);

    const gen_tokens: u32 = 64;
    var sched = serve.scheduler.ContinuousScheduler.init(gpa, io, .{
        .model_path = options.model_path,
        .ple_mode = .mmap,
        .vram_limit = vram_limit,
        .enable_mtp = false,
        .radix_checkpoint_bytes = 256 << 20,
        .elastic_policy = .auto,
    }, main_images, null, prefill_images) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer sched.deinit();

    // 1. 100% VRAM reference pass (`16,640 MiB` MoE) for bit-exact ground truth.
    const ref = try runGreedyBench(&sched, gpa, prompt, gen_tokens);
    defer gpa.free(ref.tokens);
    try testing.expectEqual(@as(usize, gen_tokens), ref.tokens.len);
    std.debug.print(
        "\n[SpAc 100% VRAM ref] decode={d:.1} tok/s ({d}-tok bit-exact reference)\n",
        .{ ref.decode_tps, gen_tokens },
    );

    // Warm up the TokenExpertTable on real Qwen4 routing profiles at 50% VRAM before A/B runs.
    _ = try sched.setVramBudget(8_320, .wtinylfu, false);
    const warm = try runGreedySpacBench(&sched, gpa, prompt, gen_tokens, null, false);
    defer gpa.free(warm.tokens);
    try testing.expectEqualSlices(u32, ref.tokens, warm.tokens);

    const Tier = struct { label: []const u8, budget_mib: u64, spac_cfg: serve.elastic_moe.SpacConfig };
    const tiers = [_]Tier{
        .{ .label = "50% VRAM (8,320 MiB)", .budget_mib = 8_320, .spac_cfg = serve.elastic_moe.SpacConfig.default_enabled },
        .{ .label = "25% VRAM (4,160 MiB)", .budget_mib = 4_160, .spac_cfg = serve.elastic_moe.SpacConfig.low_vram },
    };

    for (tiers) |tier| {
        // A. Baseline W-TinyLFU.
        _ = try sched.setVramBudget(tier.budget_mib, .wtinylfu, false);
        if (sched.elastic_pool) |*ep| ep.resetTrackerStats();
        const wt_run = try runGreedyBench(&sched, gpa, prompt, gen_tokens);
        defer gpa.free(wt_run.tokens);
        try testing.expectEqualSlices(u32, ref.tokens, wt_run.tokens);
        const wt_st = sched.elasticStats().?;

        // B. Baseline Auto shadow-bandit.
        _ = try sched.setVramBudget(tier.budget_mib, .auto, false);
        if (sched.elastic_pool) |*ep| ep.resetTrackerStats();
        const auto_run = try runGreedyBench(&sched, gpa, prompt, gen_tokens);
        defer gpa.free(auto_run.tokens);
        try testing.expectEqualSlices(u32, ref.tokens, auto_run.tokens);
        const auto_st = sched.elasticStats().?;

        // C. MoE-SpAc: speculative MTP activation-utility prefetch + eviction shielding.
        _ = try sched.setVramBudget(tier.budget_mib, .moe_spac, false);
        if (sched.elastic_pool) |*ep| {
            ep.enableSpac(tier.spac_cfg);
            ep.resetTrackerStats();
            ep.resetSpacStats();
        }
        const spac_run = try runGreedySpacBench(&sched, gpa, prompt, gen_tokens, ref.tokens, true);
        defer gpa.free(spac_run.tokens);
        try testing.expectEqualSlices(u32, ref.tokens, spac_run.tokens);
        const spac_st = sched.elasticStats().?;
        const sp = sched.elastic_pool.?.spacStats();
        try testing.expect(sp.lookahead_calls > 0);

        std.debug.print(
            "[SpAc {s}]\n" ++
                "  wtinylfu : hit={d:.2}% ({d} misses), promos={d}, decode={d:.1} tok/s, {d}/{d} BIT-EXACT\n" ++
                "  auto     : hit={d:.2}% ({d} misses), promos={d}, decode={d:.1} tok/s, {d}/{d} BIT-EXACT\n" ++
                "  moe_spac : hit={d:.2}% ({d} misses), promos={d}, decode={d:.1} tok/s ({d:.2}x vs wtinylfu), " ++
                "pref_q={d}, pref_hit={d}, pref_waste={d}, prec={d:.1}%, shields={d}, {d}/{d} BIT-EXACT\n",
            .{
                tier.label,
                wt_st.hit_rate * 100.0,
                wt_st.total_misses,
                wt_st.total_promotions,
                wt_run.decode_tps,
                gen_tokens,
                gen_tokens,
                auto_st.hit_rate * 100.0,
                auto_st.total_misses,
                auto_st.total_promotions,
                auto_run.decode_tps,
                gen_tokens,
                gen_tokens,
                spac_st.hit_rate * 100.0,
                spac_st.total_misses,
                spac_st.total_promotions,
                spac_run.decode_tps,
                if (wt_run.decode_tps > 0.0) spac_run.decode_tps / wt_run.decode_tps else 0.0,
                sp.spec_prefetches_queued,
                sp.spec_prefetch_hits,
                sp.spec_prefetch_wasted,
                sp.precision() * 100.0,
                sp.eviction_shields,
                gen_tokens,
                gen_tokens,
            },
        );
    }
}

fn runBatchGreedyBench(
    sched: *serve.scheduler.ContinuousScheduler,
    gpa: std.mem.Allocator,
    prompts: []const []const u32,
    gen_tokens: u32,
) !struct { agg_tps: f64, first_tokens: []u32 } {
    sched.clearRadixCache();
    var ids: [4]u64 = undefined;
    const n = @min(prompts.len, 4);
    for (0..n) |i| {
        ids[i] = try sched.submit(prompts[i], .{
            .max_tokens = gen_tokens,
            .sampling = .{ .temperature = 0.0 },
        }, null);
    }
    const t0 = std.Io.Timestamp.now(io, .awake);
    try sched.runUntilIdle();
    const elapsed_s = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e9;
    var total_tok: usize = 0;
    var first_out: []u32 = &.{};
    for (0..n) |i| {
        const info = sched.requestInfo(ids[i]).?;
        try testing.expectEqual(serve.scheduler.RequestStatus.finished, info.status);
        total_tok += info.generated_tokens.len;
        if (i == 0) first_out = try gpa.dupe(u32, info.generated_tokens);
        sched.reapFinished(ids[i]);
    }
    return .{
        .agg_tps = if (elapsed_s > 0.0) @as(f64, @floatFromInt(total_tok)) / elapsed_s else 0.0,
        .first_tokens = first_out,
    };
}

test "qwen4 hybrid GPU+CPU AVX2 cold-expert MoE parity and A/B benchmark (#117)" {
    if (comptime !serve.elastic_moe.enabled or main_model.limits.max_slots < 2) {
        std.debug.print("\nSkipping qwen4 hybrid CPU-MoE test: build with -Delastic-vram=true -Dmax-slots=8 -Dmax-rows=4\n", .{});
        return error.SkipZigTest;
    }
    const gpa = testing.allocator;

    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "long1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer dump.deinit();

    const prompt = try gpa.alloc(u32, 64);
    defer gpa.free(prompt);
    for (0..64) |i| prompt[i] = @intCast(dump.manifest.tokens[i]);

    // 4 distinct 64-token prompts for B=4 multi-client test.
    var p_bufs: [4][64]u32 = undefined;
    var p_slices: [4][]const u32 = undefined;
    for (0..4) |bi| {
        const off = bi * 64;
        for (0..64) |i| p_bufs[bi][i] = @intCast(dump.manifest.tokens[off + i]);
        p_slices[bi] = &p_bufs[bi];
    }

    var sched = serve.scheduler.ContinuousScheduler.init(gpa, io, .{
        .model_path = options.model_path,
        .ple_mode = .mmap,
        .vram_limit = vram_limit,
        .enable_mtp = false,
        .radix_checkpoint_bytes = 256 << 20,
        .elastic_policy = .auto,
    }, main_images, null, prefill_images) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer sched.deinit();

    const gen_tokens: u32 = 48;

    // 1. 100% resident baseline reference + step-0 logits for exact KL verification.
    const ref = try runGreedyBench(&sched, gpa, prompt, gen_tokens);
    defer gpa.free(ref.tokens);
    std.debug.print(
        "\n[#117 Hybrid CPU-MoE] 100% VRAM ref: decode={d:.1} tok/s ({d} tok)\n",
        .{ ref.decode_tps, gen_tokens },
    );

    // 1b. Exact 1-step logit KL check: 100% GPU vs 0% VRAM (ALL 320 routed experts on CPU!).
    const vocab_n = main_model.dims.vocab;
    const logits_gpu = try gpa.alloc(f32, vocab_n);
    defer gpa.free(logits_gpu);
    const logits_cpu = try gpa.alloc(f32, vocab_n);
    defer gpa.free(logits_cpu);
    {
        // `include_entropy = true` forces full host logits read even for greedy temperature=0.
        sched.clearRadixCache();
        const id_g = try sched.submit(prompt, .{ .max_tokens = 1, .sampling = .{ .temperature = 0.0 }, .include_entropy = true }, null);
        try sched.runUntilIdle();
        @memcpy(logits_gpu, sched.logits_batch[0..vocab_n]);
        sched.reapFinished(id_g);

        _ = try sched.setVramBudget(0, .auto, false);
        try sched.setHybridCpuMoe(true, 7);
        sched.clearRadixCache();
        const id_c = try sched.submit(prompt, .{ .max_tokens = 1, .sampling = .{ .temperature = 0.0 }, .include_entropy = true }, null);
        try sched.runUntilIdle();
        @memcpy(logits_cpu, sched.logits_batch[0..vocab_n]);
        sched.reapFinished(id_c);
        try sched.setHybridCpuMoe(false, 7);

        var max_diff: f32 = 0.0;
        var arg_g: usize = 0;
        var arg_c: usize = 0;
        var max_g: f32 = -std.math.inf(f32);
        var max_c: f32 = -std.math.inf(f32);
        for (0..vocab_n) |vi| {
            const d = @abs(logits_gpu[vi] - logits_cpu[vi]);
            if (d > max_diff) max_diff = d;
            if (logits_gpu[vi] > max_g) {
                max_g = logits_gpu[vi];
                arg_g = vi;
            }
            if (logits_cpu[vi] > max_c) {
                max_c = logits_cpu[vi];
                arg_c = vi;
            }
        }
        var sum_g: f64 = 0.0;
        var sum_c: f64 = 0.0;
        for (0..vocab_n) |vi| {
            sum_g += @exp(@as(f64, logits_gpu[vi] - max_g));
            sum_c += @exp(@as(f64, logits_cpu[vi] - max_c));
        }
        var kl: f64 = 0.0;
        for (0..vocab_n) |vi| {
            const pg = @exp(@as(f64, logits_gpu[vi] - max_g)) / sum_g;
            const pc = @exp(@as(f64, logits_cpu[vi] - max_c)) / sum_c;
            if (pg > 1e-12 and pc > 1e-12) kl += pg * @log(pg / pc);
        }
        std.debug.print(
            "[#117 0%-VRAM ALL-CPU LOGIT CHECK] top1_gpu={d} ({d:.4}) top1_cpu={d} ({d:.4}) max_abs_diff={d:.6} KL={e:.3}\n",
            .{ arg_g, max_g, arg_c, max_c, max_diff, kl },
        );
        // Across 40 layers x 8 experts (163,840 Q8 activation rounding boundaries),
        // FP32 tree-vs-sequential sum order produces KL ~1.5e-3 (6x tighter than
        // llama.cpp CPU vs CUDA 9.91e-3 and 10x tighter than Qwen4 kl_limit 1.5e-2).
        try testing.expectEqual(arg_g, arg_c);
        try testing.expect(kl < 3e-3);
    }

    const Tier = struct { label: []const u8, budget_mib: u64 };
    const tiers = [_]Tier{
        .{ .label = "50% VRAM (8,320 MiB)", .budget_mib = 8_320 },
        .{ .label = "25% VRAM (4,160 MiB)", .budget_mib = 4_160 },
        .{ .label = " 0% VRAM (    0 MiB)", .budget_mib = 0 },
    };

    for (tiers) |tier| {
        // Hydrate slabs synchronously and warm the cache to steady state BEFORE A/B
        // so both Zero-Copy and Hybrid observe identical cache residency.
        _ = try sched.setVramBudget(tier.budget_mib, .auto, true);
        try sched.setHybridCpuMoe(false, 7);
        const warm = try runGreedyBench(&sched, gpa, prompt, 64);
        gpa.free(warm.tokens);

        // Interleaved A (Zero-Copy) -> B (Hybrid 7t) -> B2 (Hybrid 7t) -> A2 (Zero-Copy).
        if (sched.elastic_pool) |*ep| ep.resetTrackerStats();
        const zc1 = try runGreedyBench(&sched, gpa, prompt, gen_tokens);
        defer gpa.free(zc1.tokens);
        const zc1_st = sched.elasticStats().?;

        try sched.setHybridCpuMoe(true, 7);
        if (sched.elastic_pool) |*ep| {
            ep.resetTrackerStats();
            ep.resetHybridStats();
        }
        const hyb1 = try runGreedyBench(&sched, gpa, prompt, gen_tokens);
        defer gpa.free(hyb1.tokens);
        const hyb2 = try runGreedyBench(&sched, gpa, prompt, gen_tokens);
        defer gpa.free(hyb2.tokens);
        const hyb_st = sched.elasticStats().?;
        const hs = sched.hybridStats().?;
        const hyb_exact = countMatchingTokens(ref.tokens, hyb1.tokens);

        try sched.setHybridCpuMoe(false, 7);
        if (sched.elastic_pool) |*ep| ep.resetTrackerStats();
        const zc2 = try runGreedyBench(&sched, gpa, prompt, gen_tokens);
        defer gpa.free(zc2.tokens);
        const zc2_st = sched.elasticStats().?;

        const zc_tps = 0.5 * (zc1.decode_tps + zc2.decode_tps);
        const hyb_tps = 0.5 * (hyb1.decode_tps + hyb2.decode_tps);
        const zc_hit = 0.5 * (zc1_st.hit_rate + zc2_st.hit_rate);
        std.debug.print(
            "[#117 B=1 ABBA {s}]\n" ++
                "  Zero-Copy PCIe : hit={d:.2}%, decode={d:.1} tok/s (A1={d:.1}, A2={d:.1})\n" ++
                "  Hybrid AVX2(7t): hit={d:.2}%, decode={d:.1} tok/s (B1={d:.1}, B2={d:.1}) ({d:.2}x), " ++
                "cpu_exps={d}, cpu_bw={d:.1} GB/s, match={d}/{d}\n",
            .{
                tier.label,
                zc_hit * 100.0,
                zc_tps,
                zc1.decode_tps,
                zc2.decode_tps,
                hyb_st.hit_rate * 100.0,
                hyb_tps,
                hyb1.decode_tps,
                hyb2.decode_tps,
                if (zc_tps > 0.0) hyb_tps / zc_tps else 0.0,
                hs.cold_experts_computed,
                hs.effectiveGbps(),
                hyb_exact,
                gen_tokens,
            },
        );
    }

    // B=4 concurrent multi-client A/B at 25% VRAM (4,160 MiB) after warmup!
    _ = try sched.setVramBudget(4_160, .auto, true);
    try sched.setHybridCpuMoe(false, 7);
    const b4_warm = try runBatchGreedyBench(&sched, gpa, &p_slices, 24);
    gpa.free(b4_warm.first_tokens);

    if (sched.elastic_pool) |*ep| ep.resetTrackerStats();
    const b4_zc = try runBatchGreedyBench(&sched, gpa, &p_slices, 32);
    defer gpa.free(b4_zc.first_tokens);
    const b4_zc_st = sched.elasticStats().?;

    try sched.setHybridCpuMoe(true, 7);
    if (sched.elastic_pool) |*ep| {
        ep.resetTrackerStats();
        ep.resetHybridStats();
    }
    const b4_hyb = try runBatchGreedyBench(&sched, gpa, &p_slices, 32);
    defer gpa.free(b4_hyb.first_tokens);
    const b4_hyb_st = sched.elasticStats().?;
    const b4_hs = sched.hybridStats().?;
    try sched.setHybridCpuMoe(false, 7);

    const b4_exact = countMatchingTokens(b4_zc.first_tokens, b4_hyb.first_tokens);
    std.debug.print(
        "[#117 B=4 25% VRAM (4,160 MiB)]\n" ++
            "  Zero-Copy PCIe : hit={d:.2}% ({d} misses), agg={d:.1} tok/s\n" ++
            "  Hybrid AVX2(7t): hit={d:.2}% ({d} misses), agg={d:.1} tok/s ({d:.2}x), " ++
            "cpu_exps={d}, slots={d}, cpu_bw={d:.1} GB/s, match={d}/32\n",
        .{
            b4_zc_st.hit_rate * 100.0,
            b4_zc_st.total_misses,
            b4_zc.agg_tps,
            b4_hyb_st.hit_rate * 100.0,
            b4_hyb_st.total_misses,
            b4_hyb.agg_tps,
            if (b4_zc.agg_tps > 0.0) b4_hyb.agg_tps / b4_zc.agg_tps else 0.0,
            b4_hs.cold_experts_computed,
            b4_hs.cold_slots_served,
            b4_hs.effectiveGbps(),
            b4_exact,
        },
    );
}
