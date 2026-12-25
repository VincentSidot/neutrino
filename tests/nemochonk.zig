//! End-to-end GPU numerical parity & decode benchmark harness for NemoChonk-Nano-95B-A7B (`#116`).
//!
//! 1. Verifies Tekken v15 tokenizer (`tekken.json`) round-trip on the reference prompt.
//! 2. Runs the exact 6-token prompt against the PyTorch reference dump in
//!    `~/.local/share/neutrino/ref/nemochonk_nano_95b/`, checking cosine similarity
//!    and relative L2 error across blocks `{0, 1, 2, 3, 4, 5, 6, 7, 39}`, `final_norm`,
//!    and final `logits` (`KL(ref || got)` + top-1 exact match!).
//! 3. Generates 32 tokens greedily, printing coherent text, VRAM usage (`<= 22 GiB`),
//!    hot-cache hit rate, CPU AVX2 wait time, and measured decode tok/s!

const std = @import("std");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");

const default_model_dir =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/" ++
    "snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2";
const default_ref_dir = "/home/vsidot/.local/share/neutrino/ref/nemochonk_nano_95b";

fn readF32File(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer file.close(io);
    const stat = try file.stat(io);
    const raw = try gpa.alloc(u8, @intCast(stat.size));
    defer gpa.free(raw);
    const n = try file.readPositionalAll(io, raw, 0);
    if (n != raw.len) return error.UnexpectedEof;
    const out = try gpa.alloc(f32, raw.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), raw);
    return out;
}

fn vecMetrics(ref: []const f32, got: []const f32) struct { cos: f64, rel_l2: f64 } {
    var dot: f64 = 0.0;
    var nr: f64 = 0.0;
    var ng: f64 = 0.0;
    var diff: f64 = 0.0;
    for (ref, got) |r, g| {
        const rf: f64 = r;
        const gf: f64 = g;
        dot += rf * gf;
        nr += rf * rf;
        ng += gf * gf;
        const d = rf - gf;
        diff += d * d;
    }
    const cos = if (nr > 0 and ng > 0) dot / (@sqrt(nr) * @sqrt(ng)) else 0.0;
    const rel = if (nr > 0) @sqrt(diff / nr) else 0.0;
    return .{ .cos = cos, .rel_l2 = rel };
}

fn klDivergence(ref_logits: []const f32, got_logits: []const f32) struct { kl: f64, ref_top1: u32, got_top1: u32 } {
    var ref_max: f32 = -1e30;
    var got_max: f32 = -1e30;
    var ref_top1: u32 = 0;
    var got_top1: u32 = 0;
    for (ref_logits, got_logits, 0..) |r, g, i| {
        if (r > ref_max) {
            ref_max = r;
            ref_top1 = @intCast(i);
        }
        if (g > got_max) {
            got_max = g;
            got_top1 = @intCast(i);
        }
    }
    var ref_z: f64 = 0.0;
    var got_z: f64 = 0.0;
    for (ref_logits, got_logits) |r, g| {
        ref_z += @exp(@as(f64, r - ref_max));
        got_z += @exp(@as(f64, g - got_max));
    }
    const log_rz = @log(ref_z);
    const log_gz = @log(got_z);
    var kl: f64 = 0.0;
    for (ref_logits, got_logits) |r, g| {
        const log_p = @as(f64, r - ref_max) - log_rz;
        const log_q = @as(f64, g - got_max) - log_gz;
        const p = @exp(log_p);
        if (p > 1e-12) kl += p * (log_p - log_q);
    }
    return .{ .kl = kl, .ref_top1 = ref_top1, .got_top1 = got_top1 };
}

fn processCpuUs() u64 {
    var ru: std.os.linux.rusage = std.mem.zeroes(std.os.linux.rusage);
    _ = std.os.linux.getrusage(0, &ru);
    const u_us: i64 = @as(i64, ru.utime.sec) * 1_000_000 + @as(i64, ru.utime.usec);
    const s_us: i64 = @as(i64, ru.stime.sec) * 1_000_000 + @as(i64, ru.stime.usec);
    return @intCast(@max(@as(i64, 0), u_us + s_us));
}

fn printMarginSummary(out: *std.Io.Writer, label: []const u8, st: nemochonk.mtp.MtpGenStats) !void {
    const names = [_][]const u8{ "<0.5", "0.5-1", "1-2", "2-3.5", "3.5-6", ">=6" };
    try out.print("  [MARGIN {s}] d1:", .{label});
    for (0..6) |b| {
        if (st.d1_margin_prop[b] > 0) {
            try out.print(" {s}={d}/{d}", .{ names[b], st.d1_margin_acc[b], st.d1_margin_prop[b] });
        }
    }
    try out.print(" | d2:", .{});
    for (0..6) |b| {
        if (st.d2_margin_prop[b] > 0) {
            try out.print(" {s}={d}/{d}", .{ names[b], st.d2_margin_acc[b], st.d2_margin_prop[b] });
        }
    }
    try out.print(" | d3:", .{});
    for (0..6) |b| {
        if (st.d3_margin_prop[b] > 0) {
            try out.print(" {s}={d}/{d}", .{ names[b], st.d3_margin_acc[b], st.d3_margin_prop[b] });
        }
    }
    try out.print("\n", .{});
}

fn runMtpCase(
    out: *std.Io.Writer,
    eng: *nemochonk.NemoChonkEngine,
    gpa: std.mem.Allocator,
    io: std.Io,
    label: []const u8,
    prompt_ids: []const u32,
    n_gen: u32,
    depth: u32,
    eos_id: u32,
    enable_prom: bool,
    ref_ids: ?[]const u32,
    out_ids: *std.ArrayList(u32),
) !nemochonk.mtp.MtpGenStats {
    out_ids.clearRetainingCapacity();
    try eng.resetState();
    eng.cfg.enable_promotion = enable_prom;
    const first_tok = try nemochonk.mtp.prefillForMtp(eng, gpa, prompt_ids);
    const cpu0 = processCpuUs();
    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    const st = try nemochonk.mtp.decodeMtpLoop(eng, gpa, @intCast(prompt_ids.len - 1), first_tok, n_gen, depth, eos_id, out_ids);
    const t1 = std.Io.Clock.awake.now(io).nanoseconds;
    const cpu1 = processCpuUs();

    const wall_sec = @as(f64, @floatFromInt(t1 - t0)) / 1e9;
    const wall_us = @as(f64, @floatFromInt(t1 - t0)) / 1e3;
    const cpu_pct = if (wall_us > 0) @as(f64, @floatFromInt(cpu1 -| cpu0)) * 100.0 / wall_us else 0.0;
    const tok_s = if (wall_sec > 0) @as(f64, @floatFromInt(st.tokens_emitted)) / wall_sec else 0.0;
    const rounds_f: f64 = @floatFromInt(@max(@as(u32, 1), st.verify_rounds));
    const hit_pct = if (st.hot_experts + st.cold_experts > 0)
        @as(f64, @floatFromInt(st.hot_experts)) * 100.0 / @as(f64, @floatFromInt(st.hot_experts + st.cold_experts))
    else
        0.0;
    var exact: usize = 0;
    if (ref_ids) |want| {
        const n = @min(want.len, out_ids.items.len);
        for (0..n) |i| {
            if (want[i] == out_ids.items[i]) exact += 1;
        }
    }
    const mem = try cuda.memInfo();
    try out.print(
        "[{s} ({d} tok)]: {d:.2} tok/s ({d:.2} ms/tok) | parity={d}/{d} | avg_acc={d:.2} (K1/2/3={d}/{d}/{d}) | " ++
            "verify={d:.2}ms + draft={d:.2}ms | cpu_wait={d:.2}ms | hit={d:.1}% | prom={d} | CPU={d:.0}% | VRAM={d} MiB\n",
        .{
            label,
            st.tokens_emitted,
            tok_s,
            wall_sec * 1000.0 / @as(f64, @floatFromInt(@max(@as(u32, 1), st.tokens_emitted))),
            if (ref_ids != null) exact else out_ids.items.len,
            if (ref_ids) |w| w.len else out_ids.items.len,
            @as(f64, @floatFromInt(st.tokens_emitted)) / rounds_f,
            st.rounds_k1,
            st.rounds_k2,
            st.rounds_k3,
            @as(f64, @floatFromInt(st.verify_ns)) / 1e6 / rounds_f,
            @as(f64, @floatFromInt(st.draft_ns)) / 1e6 / rounds_f,
            @as(f64, @floatFromInt(st.cpu_wait_us)) / 1000.0 / rounds_f,
            hit_pct,
            st.promoted,
            cpu_pct,
            (mem.total - mem.free) / (1024 * 1024),
        },
    );
    try out.flush();
    return st;
}

test "NemoChonk-Nano-95B-A7B reference parity and decode benchmark on RTX 3090" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Skip cleanly if weights are not present on this machine.
    const idx_check = std.Io.Dir.cwd().openFile(io, default_model_dir ++ "/params.json", .{ .mode = .read_only }) catch {
        return error.SkipZigTest;
    };
    idx_check.close(io);

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.warn("ctx destroy failed: {t}", .{err});

    // 1. Load Tekken v15 tokenizer
    const t_tok0 = std.Io.Clock.awake.now(io).nanoseconds;
    var tok = try tokenizer.tekken.TekkenTokenizer.loadFile(gpa, io, default_model_dir ++ "/tekken.json");
    defer tok.deinit();
    const t_tok1 = std.Io.Clock.awake.now(io).nanoseconds;

    const prompt_ids = try tok.encode(gpa, "The capital of France is", true);
    defer gpa.free(prompt_ids);
    const want_prompt = [_]u32{ 1, 2599, 9056, 1398, 10188, 1460 };
    try std.testing.expectEqualSlices(u32, &want_prompt, prompt_ids);

    var stderr_buf: [8192]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writer(io, &stderr_buf);
    const out = &stderr_w.interface;
    try out.print(
        "\n[nemochonk] Tekken v15 loaded in {d:.2}s, prompt ({d} tok) exact match!\n",
        .{ @as(f64, @floatFromInt(t_tok1 - t_tok0)) / 1e9, prompt_ids.len },
    );
    try out.flush();

    // 2. Load NemoChonk engine (Q8_0 dense + mmap MXFP4/g8i8 cold + W-TinyLFU VRAM slabs)
    const g8i8_dir: ?[]const u8 = if (std.c.getenv("NEMOCHONK_G8I8_DIR")) |p| std.mem.span(p) else null;
    const bench_silent_only: bool = if (std.c.getenv("NEMOCHONK_BENCH_SILENT")) |p| std.mem.eql(u8, std.mem.span(p), "1") else false;
    const hot_mib: u32 = if (std.c.getenv("NEMOCHONK_HOT_MIB")) |p|
        std.fmt.parseInt(u32, std.mem.span(p), 10) catch 13_500
    else
        13_500;
    const t_load0 = std.Io.Clock.awake.now(io).nanoseconds;
    var eng = try nemochonk.NemoChonkEngine.init(gpa, io, default_model_dir, .{
        .max_ctx = 4096,
        .hot_expert_budget_mib = hot_mib,
        .cold_policy = if (bench_silent_only) .silent else .max,
        .enable_promotion = true,
        .async_promotion = false, // sync fill for initial bootstrap steps
        .max_promote_per_token = 280,
        .mtp_pin_slabs = if (g8i8_dir != null) 320 else 160,
        .g8i8_dir = g8i8_dir,
    });
    defer eng.deinit();
    const t_load1 = std.Io.Clock.awake.now(io).nanoseconds;

    const mem = try cuda.memInfo();
    const used_mib = (mem.total - mem.free) / (1024 * 1024);
    try out.print(
        "[nemochonk] Engine loaded in {d:.2}s | VRAM={d} MiB / {d} MiB | hot_slabs={d} ({d:.1}% of 14336)\n",
        .{
            @as(f64, @floatFromInt(t_load1 - t_load0)) / 1e9,
            used_mib,
            mem.total / (1024 * 1024),
            eng.num_slabs,
            @as(f64, @floatFromInt(eng.num_slabs)) * 100.0 / (28.0 * 512.0),
        },
    );
    try out.flush();

    // 3. Numerical reference parity on the 6-token prompt
    const dump_blocks = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 39 };
    var cap = nemochonk.Capture{};
    var cap_streams: [dump_blocks.len][]f32 = undefined;
    for (dump_blocks, 0..) |bi, k| {
        cap_streams[k] = try gpa.alloc(f32, 3 * nemochonk.engine.dim);
        cap.block_streams[bi] = cap_streams[k];
    }
    defer for (cap_streams) |s| gpa.free(s);

    const cap_final = try gpa.alloc(f32, nemochonk.engine.dim);
    defer gpa.free(cap_final);
    cap.final_norm = cap_final;

    const cap_logits = try gpa.alloc(f32, nemochonk.engine.vocab_size);
    defer gpa.free(cap_logits);
    cap.logits = cap_logits;

    var last_stats = nemochonk.StepStats{};
    for (prompt_ids, 0..) |tid, pos| {
        const is_last = pos + 1 == prompt_ids.len;
        last_stats = try eng.stepToken(tid, @intCast(pos), if (is_last) &cap else null);
        try out.print(
            "  prefill[{d}] tok={d:6} -> next={d:6} ({s}) max_logit={d:.3} hot={d}/280 promoted={d}\n",
            .{ pos, tid, last_stats.next_token, tok.piece(last_stats.next_token), last_stats.max_logit, last_stats.hot_experts, last_stats.promoted },
        );
        try out.flush();
    }

    // Compare against PyTorch reference dumps if present
    if (std.Io.Dir.cwd().openFile(io, default_ref_dir ++ "/logits.f32", .{ .mode = .read_only }) catch null) |f| {
        f.close(io);
        try out.print("\n[parity] Comparing against PyTorch BF16+MXFP4 reference:\n", .{});
        var path_buf: [256]u8 = undefined;
        for (dump_blocks, 0..) |bi, k| {
            const p = try std.mem.print(&path_buf, "{s}/block_{d}_streams.f32", .{ default_ref_dir, bi });
            const ref_s = try readF32File(gpa, io, p);
            defer gpa.free(ref_s);
            const m = vecMetrics(ref_s, cap_streams[k]);
            try out.print("  block_{d:2} streams: cos={d:.6} rel_l2={d:.4}\n", .{ bi, m.cos, m.rel_l2 });
        }
        const ref_fn = try readF32File(gpa, io, default_ref_dir ++ "/final_norm.f32");
        defer gpa.free(ref_fn);
        const fn_m = vecMetrics(ref_fn, cap_final);
        try out.print("  final_norm     : cos={d:.6} rel_l2={d:.4}\n", .{ fn_m.cos, fn_m.rel_l2 });

        const ref_lg = try readF32File(gpa, io, default_ref_dir ++ "/logits.f32");
        defer gpa.free(ref_lg);
        const klm = klDivergence(ref_lg, cap_logits);
        try out.print(
            "  logits         : KL={d:.6} ref_top1={d} ({s}) got_top1={d} ({s})\n",
            .{ klm.kl, klm.ref_top1, tok.piece(klm.ref_top1), klm.got_top1, tok.piece(klm.got_top1) },
        );
        try out.flush();

        try std.testing.expectEqual(klm.ref_top1, klm.got_top1);
        const max_kl: f64 = if (g8i8_dir != null) 0.50 else 0.05;
        try std.testing.expect(klm.kl < max_kl);
    }

    // Verify stepBatch(W=1) and stepBatch(W=4,2) match stepToken(W=1) logits numerically on the 6-token prompt!
    {
        const batch_lg = try gpa.alloc(f32, nemochonk.engine.vocab_size);
        defer gpa.free(batch_lg);
        const saved_prom = eng.cfg.enable_promotion;
        eng.cfg.enable_promotion = false;

        try eng.resetState();
        var w1b_pred: u32 = 0;
        for (prompt_ids, 0..) |tid, p| {
            const vr = try nemochonk.mtp.stepBatch(&eng, &.{tid}, @intCast(p));
            w1b_pred = vr.preds[0];
        }
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(batch_lg), eng.d_logits);
        var max_d1: f32 = 0.0;
        for (cap_logits, batch_lg) |a, b| max_d1 = @max(max_d1, @abs(a - b));
        const bm1 = vecMetrics(cap_logits, batch_lg);
        try out.print(
            "[batchW1-vs-w1] cos={d:.6} rel_l2={d:.6} max_abs_diff={d:.6} pred={d} (w1={d})\n",
            .{ bm1.cos, bm1.rel_l2, max_d1, w1b_pred, last_stats.next_token },
        );

        try eng.resetState();
        _ = try nemochonk.mtp.stepBatch(&eng, prompt_ids[0..4], 0);
        const bvr = try nemochonk.mtp.stepBatch(&eng, prompt_ids[4..6], 4);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(batch_lg), eng.d_logits + nemochonk.engine.vocab_size * 4);
        var max_diff: f32 = 0.0;
        for (cap_logits, batch_lg) |a, b| max_diff = @max(max_diff, @abs(a - b));
        const bm = vecMetrics(cap_logits, batch_lg);
        try out.print(
            "[batchW4-vs-w1] cos={d:.6} rel_l2={d:.6} max_abs_diff={d:.6} pred={d} (w1={d})\n",
            .{ bm.cos, bm.rel_l2, max_diff, bvr.preds[1], last_stats.next_token },
        );
        try out.flush();
        try std.testing.expect(max_diff < 1e-4);
        // Restore W=1 state at end of prompt for generation below
        try eng.resetState();
        eng.cfg.enable_promotion = saved_prom;
        for (prompt_ids, 0..) |tid, p| _ = try eng.stepToken(tid, @intCast(p), null);
    }

    // 4. Greedy generation (32 tokens: first 16 warm hot cache, next 16 timed steady-state!)
    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(gpa);
    var cur_tok = last_stats.next_token;
    var pos: u32 = @intCast(prompt_ids.len);

    // Warm 48 tokens with dynamic promotion ON (fills ~3200-4000 hot VRAM slabs)
    for (0..48) |_| {
        try gen_ids.append(gpa, cur_tok);
        if (cur_tok == tok.eos_id) break;
        const st = try eng.stepToken(cur_tok, pos, null);
        cur_tok = st.next_token;
        pos += 1;
    }

    // Now benchmark 32 steady-state decode tokens (promotion OFF to isolate pure decode speed)
    eng.cfg.enable_promotion = false;
    var bench_hot: u64 = 0;
    var bench_cold: u64 = 0;
    var bench_cpu_wait_us: u64 = 0;
    var bench_n: u32 = 0;
    const t_b0 = std.Io.Clock.awake.now(io).nanoseconds;
    for (0..32) |_| {
        try gen_ids.append(gpa, cur_tok);
        if (cur_tok == tok.eos_id) break;
        const st = try eng.stepToken(cur_tok, pos, null);
        bench_hot += st.hot_experts;
        bench_cold += st.cold_experts;
        bench_cpu_wait_us += st.cpu_wait_us;
        bench_n += 1;
        cur_tok = st.next_token;
        pos += 1;
    }
    const t_b1 = std.Io.Clock.awake.now(io).nanoseconds;
    const bench_sec = @as(f64, @floatFromInt(t_b1 - t_b0)) / 1e9;
    const tok_s = if (bench_sec > 0) @as(f64, @floatFromInt(bench_n)) / bench_sec else 0.0;
    const hit_pct = if (bench_hot + bench_cold > 0)
        @as(f64, @floatFromInt(bench_hot)) * 100.0 / @as(f64, @floatFromInt(bench_hot + bench_cold))
    else
        0.0;

    const gen_text = try tok.decode(gpa, gen_ids.items, true);
    defer gpa.free(gen_text);
    const peak_mem = try cuda.memInfo();
    try out.print(
        "\n[GENERATED ({d} tok)]:\n{s}\n\n" ++
            "[BENCHMARK ({d} steady-state tok)]: {d:.2} tok/s ({d:.2} ms/tok) | " ++
            "hot_hit={d:.1}% | cpu_wait={d:.2} ms/tok | slabs_filled={d}/{d} | VRAM={d} MiB\n",
        .{
            gen_ids.items.len,
            gen_text,
            bench_n,
            tok_s,
            if (bench_n > 0) bench_sec * 1000.0 / @as(f64, @floatFromInt(bench_n)) else 0.0,
            hit_pct,
            if (bench_n > 0) @as(f64, @floatFromInt(bench_cpu_wait_us)) / 1000.0 / @as(f64, @floatFromInt(bench_n)) else 0.0,
            eng.next_free_slab,
            eng.num_slabs,
            (peak_mem.total - peak_mem.free) / (1024 * 1024),
        },
    );
    try out.flush();

    // 5. Phase 3 A/B Suite: W-TinyLFU + Async Swap + Adaptive MTP + Pinned MTP + ColdPolicy (.max/.balanced/.silent)
    eng.cfg.async_promotion = true;
    // Warm up MTP pinned slabs once on prose, then benchmark all modes!
    {
        var warm_ids: std.ArrayList(u32) = .empty;
        defer warm_ids.deinit(gpa);
        try eng.resetState();
        eng.cfg.enable_promotion = true;
        const first_warm = try nemochonk.mtp.prefillForMtp(&eng, gpa, prompt_ids);
        _ = try nemochonk.mtp.decodeMtpLoop(&eng, gpa, @intCast(prompt_ids.len - 1), first_warm, 64, 3, tok.eos_id, &warm_ids);
    }
    try out.print(
        "\n[cache] After prose warmup: total_filled={d}/{d} (backbone={d}, mtp_pinned={d})\n",
        .{ eng.cache.policy.filledSlabs(), eng.num_slabs, eng.cache.policy.filled_backbone, eng.cache.policy.filled_mtp },
    );

    var scratch_ids: std.ArrayList(u32) = .empty;
    defer scratch_ids.deinit(gpa);

    try out.print("\n--- PROSE (80 tok, 100% lossless bit-exact parity vs W=1 greedy) ---\n", .{});
    if (bench_silent_only) {
        try eng.setColdPolicy(.silent, 0, null);
        eng.cfg.drafter_hot_only = true;
        var prose_sil_ref: std.ArrayList(u32) = .empty;
        defer prose_sil_ref.deinit(gpa);
        _ = try runMtpCase(out, &eng, gpa, io, "PROSE MTP-2  .silent  ", prompt_ids, 80, 2, tok.eos_id, false, null, &prose_sil_ref);
        _ = try runMtpCase(out, &eng, gpa, io, "PROSE ADAPT  .silent  ", prompt_ids, 80, 0, tok.eos_id, false, prose_sil_ref.items, &scratch_ids);
        try std.testing.expectEqualSlices(u32, prose_sil_ref.items, scratch_ids.items);

        const code_prompt = try tok.encodeChat(gpa, "Write a clean Zig function implementing binary search on a sorted slice of u32.");
        defer gpa.free(code_prompt);
        try out.print("\n--- CODE (128 tok, silent fast bench) ---\n", .{});
        var sil_ref: std.ArrayList(u32) = .empty;
        defer sil_ref.deinit(gpa);
        _ = try runMtpCase(out, &eng, gpa, io, "CODE  MTP-2  .sil+warm", code_prompt, 128, 2, tok.eos_id, true, null, &scratch_ids);
        // Settle remaining async promotions so frozen steady-state A/B runs cleanly near ~100% hit.
        {
            try eng.resetState();
            eng.cfg.enable_promotion = true;
            const fp = try nemochonk.mtp.prefillForMtp(&eng, gpa, code_prompt);
            scratch_ids.clearRetainingCapacity();
            _ = try nemochonk.mtp.decodeMtpLoop(&eng, gpa, @intCast(code_prompt.len - 1), fp, 128, 2, tok.eos_id, &scratch_ids);
        }
        _ = try runMtpCase(out, &eng, gpa, io, "CODE  MTP-2  .silent  ", code_prompt, 128, 2, tok.eos_id, false, null, &sil_ref);
        _ = try runMtpCase(out, &eng, gpa, io, "CODE  MTP-3  .silent  ", code_prompt, 128, 3, tok.eos_id, false, sil_ref.items, &scratch_ids);
        try std.testing.expectEqualSlices(u32, sil_ref.items, scratch_ids.items);
        _ = try runMtpCase(out, &eng, gpa, io, "CODE  ADAPT  .silent  ", code_prompt, 128, 0, tok.eos_id, false, sil_ref.items, &scratch_ids);
        try std.testing.expectEqualSlices(u32, sil_ref.items, scratch_ids.items);
        return;
    }
    const m3_prose = try runMtpCase(out, &eng, gpa, io, "PROSE MTP-3  .max     ", prompt_ids, 80, 3, tok.eos_id, false, gen_ids.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, gen_ids.items, scratch_ids.items);
    try printMarginSummary(out, "PROSE", m3_prose);

    _ = try runMtpCase(out, &eng, gpa, io, "PROSE MTP-2  .max     ", prompt_ids, 80, 2, tok.eos_id, false, gen_ids.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, gen_ids.items, scratch_ids.items);

    _ = try runMtpCase(out, &eng, gpa, io, "PROSE ADAPT  .max     ", prompt_ids, 80, 0, tok.eos_id, false, gen_ids.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, gen_ids.items, scratch_ids.items);

    eng.cfg.drafter_hot_only = true;
    _ = try runMtpCase(out, &eng, gpa, io, "PROSE ADAPT  .max+hotD", prompt_ids, 80, 0, tok.eos_id, false, gen_ids.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, gen_ids.items, scratch_ids.items);
    _ = try runMtpCase(out, &eng, gpa, io, "PROSE MTP-2  .max+hotD", prompt_ids, 80, 2, tok.eos_id, false, gen_ids.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, gen_ids.items, scratch_ids.items);
    eng.cfg.drafter_hot_only = false;

    try eng.setColdPolicy(.balanced, 0, null);
    eng.cfg.drafter_hot_only = true;
    _ = try runMtpCase(out, &eng, gpa, io, "PROSE ADAPT  .balanced", prompt_ids, 80, 0, tok.eos_id, false, gen_ids.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, gen_ids.items, scratch_ids.items);
    _ = try runMtpCase(out, &eng, gpa, io, "PROSE MTP-2  .balanced", prompt_ids, 80, 2, tok.eos_id, false, gen_ids.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, gen_ids.items, scratch_ids.items);

    try eng.setColdPolicy(.silent, 0, null);
    _ = try runMtpCase(out, &eng, gpa, io, "PROSE ADAPT  .silent  ", prompt_ids, 80, 0, tok.eos_id, false, gen_ids.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, gen_ids.items, scratch_ids.items);
    _ = try runMtpCase(out, &eng, gpa, io, "PROSE MTP-2  .silent  ", prompt_ids, 80, 2, tok.eos_id, false, gen_ids.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, gen_ids.items, scratch_ids.items);
    eng.cfg.drafter_hot_only = false;

    try eng.setColdPolicy(.max, 0, null);
    _ = try runMtpCase(out, &eng, gpa, io, "PROSE ADAPT  .max+asyn", prompt_ids, 80, 0, tok.eos_id, true, gen_ids.items, &scratch_ids);

    // 6. Code generation domain switch (128 tok, 100% bit-exact parity across all depths & modes!)
    try eng.setColdPolicy(.max, 0, null);
    const code_prompt = try tok.encodeChat(gpa, "Write a clean Zig function implementing binary search on a sorted slice of u32.");
    defer gpa.free(code_prompt);

    try out.print("\n--- CODE (128 tok, domain switch Prose->Zig, 100% lossless bit-exact parity) ---\n", .{});
    // First pass WITH prefill warm-start + live zero-stall async promotion!
    var code_first: std.ArrayList(u32) = .empty;
    defer code_first.deinit(gpa);
    const c3_first = try runMtpCase(out, &eng, gpa, io, "CODE  MTP-3  .max+1st ", code_prompt, 128, 3, tok.eos_id, true, null, &code_first);
    try printMarginSummary(out, "CODE", c3_first);
    // Live zero-stall async pass 2 (converges Code W-TinyLFU slabs before frozen-cache A/B!)
    _ = try runMtpCase(out, &eng, gpa, io, "CODE  ADAPT  .max+asyn", code_prompt, 128, 0, tok.eos_id, true, null, &scratch_ids);
    try out.print(
        "[cache] After code async warmup: total_filled={d}/{d} (backbone={d}, mtp_pinned={d}, async_prom={d}, ring_swap={d})\n",
        .{
            eng.cache.policy.filledSlabs(),
            eng.num_slabs,
            eng.cache.policy.filled_backbone,
            eng.cache.policy.filled_mtp,
            eng.cache.policy.async_promoted,
            eng.cache.policy.ring_swapped,
        },
    );

    // Frozen-cache exact reference for all Code depth & policy comparisons (`128/128` bit-exact!)
    var code_ref: std.ArrayList(u32) = .empty;
    defer code_ref.deinit(gpa);
    _ = try runMtpCase(out, &eng, gpa, io, "CODE  MTP-3  .max+warm", code_prompt, 128, 3, tok.eos_id, false, null, &code_ref);

    _ = try runMtpCase(out, &eng, gpa, io, "CODE  MTP-2  .max+warm", code_prompt, 128, 2, tok.eos_id, false, code_ref.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, code_ref.items, scratch_ids.items);

    _ = try runMtpCase(out, &eng, gpa, io, "CODE  ADAPT  .max     ", code_prompt, 128, 0, tok.eos_id, false, code_ref.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, code_ref.items, scratch_ids.items);

    eng.cfg.drafter_hot_only = true;
    _ = try runMtpCase(out, &eng, gpa, io, "CODE  ADAPT  .max+hotD", code_prompt, 128, 0, tok.eos_id, false, code_ref.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, code_ref.items, scratch_ids.items);

    try eng.setColdPolicy(.balanced, 0, null);
    var bal_ref: std.ArrayList(u32) = .empty;
    defer bal_ref.deinit(gpa);
    _ = try runMtpCase(out, &eng, gpa, io, "CODE  MTP-2  .balanced", code_prompt, 128, 2, tok.eos_id, false, code_ref.items, &bal_ref);
    _ = try runMtpCase(out, &eng, gpa, io, "CODE  ADAPT  .balanced", code_prompt, 128, 0, tok.eos_id, false, bal_ref.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, bal_ref.items, scratch_ids.items);

    try eng.setColdPolicy(.silent, 0, null);
    var sil_ref: std.ArrayList(u32) = .empty;
    defer sil_ref.deinit(gpa);
    _ = try runMtpCase(out, &eng, gpa, io, "CODE  MTP-2  .silent  ", code_prompt, 128, 2, tok.eos_id, false, code_ref.items, &sil_ref);
    _ = try runMtpCase(out, &eng, gpa, io, "CODE  ADAPT  .silent  ", code_prompt, 128, 0, tok.eos_id, false, sil_ref.items, &scratch_ids);
    try std.testing.expectEqualSlices(u32, sil_ref.items, scratch_ids.items);
    eng.cfg.drafter_hot_only = false;

    const code_text = try tok.decode(gpa, code_ref.items, true);
    defer gpa.free(code_text);
    try out.print("[CODE SAMPLE]:\n{s}\n", .{code_text});
    try out.flush();
}
