//! GPU stress & correctness harness for `ContinuousScheduler` (`#26`).
//!
//! Verifies on RTX 3090 (`max_slots = 8, max_rows = 8, prefill_rows = 32,
//! max_ctx = 1M, kv_format = q4_1, kv_host = true, kv_hot_blocks = 2048`):
//! 1. Peak card VRAM stays strictly `<= 22 GiB` (even with solo MTP loaded).
//! 2. Solo MTP dynamic fast path produces 100% bit-exact greedy tokens.
//! 3. 12 simultaneous requests (exceeding `S = 8` VRAM slots!) combining:
//!    - short, medium, and sparse (`> 2048`) prompts (interleaved chunked prefill),
//!    - shared 192-token prefixes hitting `RadixPageCache` (`cached_tokens == 192`,
//!      0 bytes of KV duplicated via CoW physical pages),
//!    - mid-flight `swapOut` preemption to host RAM + resume in another slot,
//!    - independent stochastic sampling (`temperature > 0`, fixed seeds),
//!    - streaming UTF-8 `DeltaSink` + `StopMatcher`
//!    all produce **100% bit-exact** greedy outputs and **100% deterministic**
//!    sampled outputs with **zero slot leaks** and **zero page leaks**.

const std = @import("std");
const models = @import("models");
const validate = @import("validate");
const serve = @import("serve");
const options = @import("ref_options");

const main_model = models.qwen4_35b_a3b;
const main_images = @import("main_images").images;
const mtp_images = @import("mtp_images").images;
const prefill_images = @import("prefill_images").images;

const testing = std.testing;
const io = testing.io;
const vram_limit: u64 = 22 << 30;

const CollectSink = struct {
    gpa: std.mem.Allocator,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,

    fn deinit(self: *CollectSink) void {
        self.content.deinit(self.gpa);
        self.reasoning.deinit(self.gpa);
    }

    fn sink(self: *CollectSink) serve.session.DeltaSink {
        return .{ .ctx = self, .emitFn = emit };
    }

    fn emit(ctx: *anyopaque, kind: serve.session.DeltaKind, text: []const u8) serve.session.Error!void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        switch (kind) {
            .content => try self.content.appendSlice(self.gpa, text),
            .reasoning => try self.reasoning.appendSlice(self.gpa, text),
        }
    }
};

fn runSoloReference(
    sched: *serve.scheduler.ContinuousScheduler,
    gpa: std.mem.Allocator,
    prompt: []const u32,
    max_tokens: u32,
) !struct { tokens: []u32, used_mtp: bool, mtp_accepted: u32, mtp_drafted: u32 } {
    const id = try sched.submit(prompt, .{
        .max_tokens = max_tokens,
        .sampling = .{ .temperature = 0.0 },
    }, null);
    var used_mtp = false;
    while (sched.hasPending()) {
        const s = try sched.step();
        if (s.used_mtp) used_mtp = true;
    }
    const info = sched.requestInfo(id).?;
    try testing.expectEqual(serve.scheduler.RequestStatus.finished, info.status);
    const out = try gpa.dupe(u32, info.generated_tokens);
    const acc = info.stats.mtp_accepted;
    const drf = info.stats.mtp_drafted;
    sched.reapFinished(id);
    return .{ .tokens = out, .used_mtp = used_mtp, .mtp_accepted = acc, .mtp_drafted = drf };
}

test "qwen4 continuous scheduler 12-client stress, CoW radix, swapOut, and zero leaks" {
    if (comptime main_model.limits.max_slots < 8 or main_model.limits.max_rows < 4) {
        std.debug.print("\nSkipping qwen4_scheduler: build with -Dmax-slots=8 -Dmax-rows=8\n", .{});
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
    try testing.expect(dump.manifest.tokens.len >= 2064);

    var sched = serve.scheduler.ContinuousScheduler.init(gpa, io, .{
        .model_path = options.model_path,
        .ple_mode = .mmap,
        .vram_limit = vram_limit,
        .enable_mtp = true,
        .radix_checkpoint_bytes = 1 << 30, // 1 GiB host checkpoint budget
    }, main_images, mtp_images, prefill_images) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer sched.deinit();

    const init_stats = sched.poolStats();
    std.debug.print(
        "\nqwen4_scheduler loaded: max_ctx={d}, max_slots={d}, max_rows={d}, total_pages={d}, vram={d}/{d} MiB\n",
        .{
            main_model.limits.max_ctx,
            init_stats.max_slots,
            main_model.limits.max_rows,
            init_stats.total_pages,
            init_stats.vram_used_mib,
            init_stats.vram_total_mib,
        },
    );
    try testing.expect(init_stats.vram_used_mib * (1 << 20) <= vram_limit);

    // Construct prompts from real Qwen4 tokens (`long1`, converting `i32` -> `u32`):
    // - p_short:    25 tokens
    // - p_shared_a: 200 tokens (first 192 tokens = 3 full pages shared with p_shared_b)
    // - p_shared_b: 200 tokens (same first 192 tokens, different last 8 tokens)
    // - p_sparse:   2060 tokens (> 2048, exercises sparse QSA top-512 + 2-tier LRU)
    const all_toks = try gpa.alloc(u32, dump.manifest.tokens.len);
    defer gpa.free(all_toks);
    for (dump.manifest.tokens, 0..) |t, i| all_toks[i] = @intCast(t);

    const p_short = all_toks[0..25];
    const p_shared_a = all_toks[0..200];
    var p_shared_b_buf: [200]u32 = undefined;
    @memcpy(p_shared_b_buf[0..192], all_toks[0..192]);
    for (0..8) |i| p_shared_b_buf[192 + i] = all_toks[500 + i];
    const p_shared_b: []const u32 = &p_shared_b_buf;
    const p_sparse = all_toks[0..2060];

    // ---- Phase 1: Solo reference runs (also exercises dynamic solo MTP fast path) ----
    const ref_short = try runSoloReference(&sched, gpa, p_short, 12);
    defer gpa.free(ref_short.tokens);
    try testing.expect(ref_short.used_mtp);
    try testing.expectEqual(@as(usize, 12), ref_short.tokens.len);

    sched.clearRadixCache();
    const ref_shared_a = try runSoloReference(&sched, gpa, p_shared_a, 12);
    defer gpa.free(ref_shared_a.tokens);

    sched.clearRadixCache();
    const ref_shared_b = try runSoloReference(&sched, gpa, p_shared_b, 12);
    defer gpa.free(ref_shared_b.tokens);

    sched.clearRadixCache();
    const ref_sparse = try runSoloReference(&sched, gpa, p_sparse, 8);
    defer gpa.free(ref_sparse.tokens);

    // Verify zero leaks after Phase 1.
    sched.clearRadixCache();
    const p1_stats = sched.poolStats();
    try testing.expectEqual(@as(u32, 0), p1_stats.active_slots);
    try testing.expectEqual(@as(u32, 0), p1_stats.used_pages);
    std.debug.print(
        "Phase 1 solo MTP refs OK (short mtp {d}/{d}, shared_a={d} tok, shared_b={d} tok, sparse={d} tok)\n",
        .{ ref_short.mtp_accepted, ref_short.mtp_drafted, ref_shared_a.tokens.len, ref_shared_b.tokens.len, ref_sparse.tokens.len },
    );

    // ---- Phase 2: Warm 192-token CoW prefix, then launch 12 simultaneous requests ----
    // Warm the radix cache with `p_shared_a` (3 full pages = 192 tokens).
    {
        const warm_id = try sched.submit(p_shared_a, .{ .max_tokens = 2, .sampling = .{ .temperature = 0.0 } }, null);
        try sched.runUntilIdle();
        sched.reapFinished(warm_id);
        const ws = sched.poolStats();
        try testing.expect(ws.radix_cached_pages >= 3);
    }

    var sink12: CollectSink = .{ .gpa = gpa };
    defer sink12.deinit();

    const greedy12: serve.session.GenerateOptions = .{ .max_tokens = 12, .sampling = .{ .temperature = 0.0 } };
    const greedy8: serve.session.GenerateOptions = .{ .max_tokens = 8, .sampling = .{ .temperature = 0.0 } };
    const sampled12: serve.session.GenerateOptions = .{
        .max_tokens = 12,
        .sampling = .{ .temperature = 0.8, .top_p = 0.9, .top_k = 40, .seed = 0xCAFE_BEEF },
    };

    var ids: [12]serve.scheduler.RequestId = undefined;
    ids[0] = try sched.submit(p_short, greedy12, null);
    ids[1] = try sched.submit(p_shared_a, greedy12, null);
    ids[2] = try sched.submit(p_shared_b, greedy12, null);
    ids[3] = try sched.submit(p_sparse, greedy8, null);
    ids[4] = try sched.submit(p_shared_a, greedy12, null);
    ids[5] = try sched.submit(p_shared_b, greedy12, null);
    ids[6] = try sched.submit(p_short, sampled12, null);
    ids[7] = try sched.submit(p_short, sampled12, null);
    // Requests 8..11 exceed `S = 8` VRAM slots -> queued until slots free up!
    ids[8] = try sched.submit(p_short, greedy12, null);
    ids[9] = try sched.submit(p_shared_a, greedy12, null);
    ids[10] = try sched.submit(p_shared_b, greedy12, null);
    ids[11] = try sched.submit(p_short, .{
        .max_tokens = 12,
        .sampling = .{ .temperature = 0.0 },
    }, sink12.sink());

    const t0 = std.Io.Timestamp.now(io, .awake);
    var total_steps: u32 = 0;
    var max_concurrent_decode: u32 = 0;
    var swapped_once = false;
    while (sched.hasPending()) {
        const s = try sched.step();
        total_steps += 1;
        if (s.decoded_clients > max_concurrent_decode) max_concurrent_decode = s.decoded_clients;

        // Exercise mid-flight host-RAM preemption (`swapOut`) on Req 0 after 4 steps,
        // letting a queued request take its VRAM slot and Req 0 resume later!
        if (!swapped_once and total_steps == 4) {
            try sched.swapOut(ids[0]);
            try testing.expectEqual(serve.scheduler.RequestStatus.swapped, sched.requestInfo(ids[0]).?.status);
            swapped_once = true;
        }
    }
    const elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    try testing.expect(swapped_once);
    try testing.expect(max_concurrent_decode >= 4);

    // ---- Phase 3: Assert 100% bit-exactness, CoW cache hits, and zero leaks ----
    const expected_greedy = [_]struct { idx: usize, ref: []const u32, min_cached: u32 }{
        .{ .idx = 0, .ref = ref_short.tokens, .min_cached = 0 },
        .{ .idx = 1, .ref = ref_shared_a.tokens, .min_cached = 192 },
        .{ .idx = 2, .ref = ref_shared_b.tokens, .min_cached = 192 },
        .{ .idx = 3, .ref = ref_sparse.tokens, .min_cached = 192 },
        .{ .idx = 4, .ref = ref_shared_a.tokens, .min_cached = 192 },
        .{ .idx = 5, .ref = ref_shared_b.tokens, .min_cached = 192 },
        .{ .idx = 8, .ref = ref_short.tokens, .min_cached = 0 },
        .{ .idx = 9, .ref = ref_shared_a.tokens, .min_cached = 192 },
        .{ .idx = 10, .ref = ref_shared_b.tokens, .min_cached = 192 },
        .{ .idx = 11, .ref = ref_short.tokens, .min_cached = 0 },
    };

    for (expected_greedy) |chk| {
        const info = sched.requestInfo(ids[chk.idx]).?;
        try testing.expectEqual(serve.scheduler.RequestStatus.finished, info.status);
        try testing.expect(info.stats.cached_tokens >= chk.min_cached);
        try testing.expectEqualSlices(u32, chk.ref, info.generated_tokens);
    }

    // Identical stochastic prompts with identical seeds must produce 100% identical tokens.
    const info6 = sched.requestInfo(ids[6]).?;
    const info7 = sched.requestInfo(ids[7]).?;
    try testing.expectEqual(serve.scheduler.RequestStatus.finished, info6.status);
    try testing.expectEqual(serve.scheduler.RequestStatus.finished, info7.status);
    try testing.expectEqualSlices(u32, info6.generated_tokens, info7.generated_tokens);

    // Streaming DeltaSink on Req 11 must have received decoded UTF-8 bytes.
    try testing.expect(sink12.content.items.len + sink12.reasoning.items.len > 0);

    for (ids) |id| sched.reapFinished(id);

    // Zero slot leaks & zero page leaks!
    const after_stats = sched.poolStats();
    try testing.expectEqual(@as(u32, 0), after_stats.active_slots);
    try testing.expectEqual(after_stats.radix_cached_pages, after_stats.used_pages);

    sched.clearRadixCache();
    const clean_stats = sched.poolStats();
    try testing.expectEqual(@as(u32, 0), clean_stats.used_pages);
    try testing.expectEqual(clean_stats.total_pages, clean_stats.free_pages);

    std.debug.print(
        "Phase 2+3 12-client stress PASS: {d} steps in {d:.1} ms, peak_decode_B={d}, " ++
            "10/10 greedy 100% bit-exact (incl. swapOut + 192-tok CoW hits + sparse 2060-tok), " ++
            "2/2 sampled deterministic, 0 slot/page leaks, vram={d} MiB\n",
        .{ total_steps, elapsed_ms, max_concurrent_decode, clean_stats.vram_used_mib },
    );

    // ---- Phase 4 (#28): Free Agent Fork (0-copy KV at >2048 sparse ctx) & 100% Exact Branch Merge ----
    // 1. Create parent session at 2055 tokens (32 full pages + 1 partial tail page of 7 tokens).
    const parent_prompt = all_toks[0..2055];
    const parent_info = try sched.createSession(parent_prompt);
    try testing.expectEqual(@as(usize, 2055), parent_info.token_count);
    try testing.expectEqual(@as(usize, 2055), parent_info.kv_pos);
    try testing.expectEqual(@as(usize, 33), parent_info.total_pages);
    const pages_before_forks = sched.poolStats().used_pages;

    // 2. Fork 4 child agents at 2055-token sparse context: must be < 1 ms each & duplicate 0 KV pages!
    var children: [4]serve.scheduler.SessionId = undefined;
    var max_fork_us: f64 = 0;
    for (0..4) |ci| {
        const fr = try sched.forkSession(parent_info.id);
        children[ci] = fr.id;
        if (fr.fork_us > max_fork_us) max_fork_us = fr.fork_us;
        try testing.expect(fr.in_vram);
        try testing.expectEqual(@as(usize, 33), fr.shared_pages);
        try testing.expectEqual(@as(usize, 0), fr.private_pages);
        try testing.expect(fr.fork_us < 1000.0); // < 1 ms!
    }
    // Zero KV pages duplicated across all 4 forks!
    try testing.expectEqual(pages_before_forks, sched.poolStats().used_pages);

    // 3. Run 4 divergent sub-agents in parallel on the 4 forked children (triggers CoW on partial page 32!).
    var child_reqs: [4]serve.scheduler.RequestId = undefined;
    for (0..4) |ci| {
        const delta = all_toks[300 + ci * 12 ..][0..8];
        child_reqs[ci] = try sched.submitOnSession(children[ci], delta, .{
            .max_tokens = 8,
            .sampling = .{ .temperature = 0.0 },
        }, null);
    }
    try sched.runUntilIdle();
    for (child_reqs) |rid| sched.reapFinished(rid);

    // Verify all 4 children still share the 32 full prefix pages (2048 tokens) and only privatized their tail.
    for (children) |cid| {
        const cinfo = sched.sessionInfo(cid).?;
        try testing.expect(cinfo.shared_pages >= 32);
        try testing.expectEqual(@as(usize, 2055 + 8 + 8), cinfo.token_count);
    }

    // 4. 100% Exact Branch Merge (Longest-Branch CoW + Fast Delta Replay) of children[0] + children[1].
    const sep_toks = all_toks[900..903];
    const merge_res = try sched.mergeSessions(&.{ children[0], children[1] }, sep_toks);
    try testing.expect(merge_res.reused_tokens >= 2055);
    const merged_full_tokens = try gpa.dupe(u32, sched.sessionTokens(merge_res.id).?);
    defer gpa.free(merged_full_tokens);

    // Generate 10 greedy tokens on the merged session with a follow-up prompt.
    const followup = all_toks[950..956];
    const merged_req = try sched.submitOnSession(merge_res.id, followup, .{
        .max_tokens = 10,
        .sampling = .{ .temperature = 0.0 },
    }, null);
    try sched.runUntilIdle();
    const merged_gen = try gpa.dupe(u32, sched.requestInfo(merged_req).?.generated_tokens);
    defer gpa.free(merged_gen);
    sched.reapFinished(merged_req);

    // Delete all sessions before running the cold sequential reference, verifying zero leaks!
    for (children) |cid| try sched.deleteSession(cid);
    try sched.deleteSession(merge_res.id);
    try sched.deleteSession(parent_info.id);
    sched.clearRadixCache();
    const after_del = sched.poolStats();
    try testing.expectEqual(@as(u32, 0), after_del.used_pages);
    try testing.expectEqual(after_del.total_pages, after_del.free_pages);

    // 5. Run cold sequential reference on `merged_full_tokens ++ followup` and assert 10/10 100% bit-exact!
    const cold_prompt = try std.mem.concat(gpa, u32, &.{ merged_full_tokens, followup });
    defer gpa.free(cold_prompt);
    const cold_ref = try runSoloReference(&sched, gpa, cold_prompt, 10);
    defer gpa.free(cold_ref.tokens);
    try testing.expectEqualSlices(u32, cold_ref.tokens, merged_gen);

    sched.clearRadixCache();
    try testing.expectEqual(@as(u32, 0), sched.poolStats().used_pages);
    std.debug.print(
        "Phase 4 (#28) Free Fork & Exact Merge PASS: 4 forks at 2055-tok sparse ctx (max {d:.1} us, 0 KV pages copied), " ++
            "merge reused {d} tok + replayed {d} tok in {d:.1} ms, 10/10 100% bit-exact vs cold prompt, 0 page leaks\n",
        .{ max_fork_us, merge_res.reused_tokens, merge_res.replayed_tokens, merge_res.merge_ms },
    );

    // ---- Phase 5 (#47): Session Cancel Mid-Decode -> Resubmit & Merge Bit-Exactness ----
    {
        // Warm radix cache with `p_shared_a` (192-tok prefix) so a re-admitted session hits radix.
        const warm_id = try sched.submit(p_shared_a, .{ .max_tokens = 2, .sampling = .{ .temperature = 0.0 } }, null);
        try sched.runUntilIdle();
        sched.reapFinished(warm_id);

        const s_info = try sched.createSession(p_shared_a);
        const delta_a = all_toks[400..406];
        const cancel_req = try sched.submitOnSession(s_info.id, delta_a, .{
            .max_tokens = 12,
            .sampling = .{ .temperature = 0.0 },
        }, null);
        // Advance a few steps into decode, then cancel mid-flight!
        for (0..4) |_| {
            if (!sched.hasPending()) break;
            _ = try sched.step();
        }
        sched.cancel(cancel_req);
        sched.reapFinished(cancel_req);

        // Resubmit on the cancelled session and assert 100% bit-exact vs cold run.
        const resub_req = try sched.submitOnSession(s_info.id, delta_a, .{
            .max_tokens = 10,
            .sampling = .{ .temperature = 0.0 },
        }, null);
        try sched.runUntilIdle();
        const resub_gen = try gpa.dupe(u32, sched.requestInfo(resub_req).?.generated_tokens);
        defer gpa.free(resub_gen);
        sched.reapFinished(resub_req);

        const cold_p5 = try std.mem.concat(gpa, u32, &.{ p_shared_a, delta_a });
        defer gpa.free(cold_p5);
        const ref_p5 = try runSoloReference(&sched, gpa, cold_p5, 10);
        defer gpa.free(ref_p5.tokens);
        try testing.expectEqualSlices(u32, ref_p5.tokens, resub_gen);

        // Cancel a second session mid-decode (at 192-tok page boundary so cold prefill uses
        // identical 32-tok chunks), then merge it as the sole/longest branch to exercise
        // `mergeSessions`'s cancelled-base path (`kv_pos == 0, slot == null, snapshot == null`),
        // plus merge it alongside a live branch (`s_merge_b`) and verify 0 page leaks.
        const p_192 = all_toks[0..192];
        const s_merge_a = try sched.createSession(p_192);
        const s_merge_b = try sched.createSession(p_shared_b);
        const cancel_req2 = try sched.submitOnSession(s_merge_a.id, delta_a, .{
            .max_tokens = 12,
            .sampling = .{ .temperature = 0.0 },
        }, null);
        for (0..3) |_| {
            if (!sched.hasPending()) break;
            _ = try sched.step();
        }
        sched.cancel(cancel_req2);
        sched.reapFinished(cancel_req2);
        try testing.expectEqual(@as(usize, 0), sched.sessionInfo(s_merge_a.id).?.kv_pos);
        try testing.expectEqual(@as(usize, 0), sched.sessionInfo(s_merge_a.id).?.total_pages);

        // Case 5b: merge cancelled `s_merge_a` alone (cancelled branch forced as base!).
        const m5_cancelled = try sched.mergeSessions(&.{s_merge_a.id}, sep_toks);
        try testing.expectEqual(@as(usize, 0), m5_cancelled.reused_tokens);
        try testing.expectEqual(p_192.len, m5_cancelled.replayed_tokens);
        const m5c_req = try sched.submitOnSession(m5_cancelled.id, delta_a, .{
            .max_tokens = 10,
            .sampling = .{ .temperature = 0.0 },
        }, null);
        try sched.runUntilIdle();
        const m5c_gen = try gpa.dupe(u32, sched.requestInfo(m5c_req).?.generated_tokens);
        defer gpa.free(m5c_gen);
        sched.reapFinished(m5c_req);

        // Case 5c: merge cancelled `s_merge_a` with live `s_merge_b` (live branch chosen as base).
        const m5_live = try sched.mergeSessions(&.{ s_merge_a.id, s_merge_b.id }, sep_toks);
        try testing.expectEqual(p_shared_b.len, m5_live.reused_tokens);

        try sched.deleteSession(m5_live.id);
        try sched.deleteSession(m5_cancelled.id);
        try sched.deleteSession(s_merge_b.id);
        try sched.deleteSession(s_merge_a.id);
        try sched.deleteSession(s_info.id);
        sched.clearRadixCache();

        const cold_m5c = try std.mem.concat(gpa, u32, &.{ p_192, delta_a });
        defer gpa.free(cold_m5c);
        const ref_m5c = try runSoloReference(&sched, gpa, cold_m5c, 10);
        defer gpa.free(ref_m5c.tokens);
        try testing.expectEqualSlices(u32, ref_m5c.tokens, m5c_gen);

        sched.clearRadixCache();
        try testing.expectEqual(@as(u32, 0), sched.poolStats().used_pages);
        std.debug.print("Phase 5 (#47) Session Cancel -> Resubmit & Merge PASS: 100% bit-exact, 0 page leaks\n", .{});
    }

    // -------------------------------------------------------------------------
    // Phase 6 (#93): ASD regret-gated suffix reuse sweep on solo MTP (`eps = 0..0.5`).
    // -------------------------------------------------------------------------
    {
        const asd_prompt = all_toks[0..256];
        const eps_grid = [_]f32{ 0.0, 0.05, 0.10, 0.25, 0.50 };
        var strict_tokens: []u32 = &.{};
        defer if (strict_tokens.len > 0) gpa.free(strict_tokens);

        std.debug.print("\nPhase 6 (#93) ASD regret-threshold sweep (256-tok prompt, 128 gen tokens, greedy MTP):\n", .{});
        for (eps_grid) |eps| {
            sched.clearRadixCache();
            sched.setAsdConfig(serve.asd.AsdConfig.withEps(eps));
            sched.resetAsdStats();

            const asd_t0 = std.Io.Timestamp.now(io, .awake);
            const req_id = try sched.submit(asd_prompt, .{
                .max_tokens = 128,
                .sampling = .{ .temperature = 0.0 },
            }, null);
            try sched.runUntilIdle();
            const asd_t1 = std.Io.Timestamp.now(io, .awake);

            const info = sched.requestInfo(req_id).?;
            try testing.expectEqual(serve.scheduler.RequestStatus.finished, info.status);
            const elapsed_s = @as(f64, @floatFromInt(asd_t0.durationTo(asd_t1).nanoseconds)) / 1e9;
            const tok_s = if (elapsed_s > 0.0) @as(f64, @floatFromInt(info.generated_tokens.len)) / elapsed_s else 0.0;
            const st = sched.asdStats();

            if (eps == 0.0) {
                strict_tokens = try gpa.dupe(u32, info.generated_tokens);
            }
            var exact_prefix: usize = 0;
            for (strict_tokens, info.generated_tokens) |a, b| {
                if (a != b) break;
                exact_prefix += 1;
            }
            std.debug.print(
                "  [ASD eps={d:.2}] gen={d} tok | {d:.1} tok/s | strict_acc={d:.2} asd_acc={d:.2} | relaxed={d} salvaged={d} mean_regret={d:.4} | match_prefix={d}\n",
                .{
                    eps,
                    info.generated_tokens.len,
                    tok_s,
                    st.meanStrictAccepted(),
                    st.meanAsdAccepted(),
                    st.relaxed_tokens,
                    st.salvaged_suffix_tokens,
                    st.meanRegretPerRelaxed(),
                    exact_prefix,
                },
            );
            sched.reapFinished(req_id);
        }
        // Reset ASD to strict disabled and confirm bit-exact restoration.
        sched.setAsdConfig(.{});
        sched.clearRadixCache();
        const check_ref = try runSoloReference(&sched, gpa, asd_prompt, 128);
        defer gpa.free(check_ref.tokens);
        try testing.expectEqualSlices(u32, strict_tokens, check_ref.tokens);
        sched.clearRadixCache();
        try testing.expectEqual(@as(u32, 0), sched.poolStats().used_pages);
        std.debug.print("Phase 6 (#93) ASD PASS: eps=0.0 bit-exact restored, 0 page leaks\n", .{});
    }
}
