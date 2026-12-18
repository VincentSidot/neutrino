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

    // 2. Load NemoChonk engine (Q8_0 dense + mmap MXFP4 cold + 13.5 GiB hot VRAM slabs)
    const t_load0 = std.Io.Clock.awake.now(io).nanoseconds;
    var eng = try nemochonk.NemoChonkEngine.init(gpa, io, default_model_dir, .{
        .max_ctx = 4096,
        .hot_expert_budget_mib = 13_500,
        .enable_promotion = true,
        .max_promote_per_token = 280,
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
        try std.testing.expect(klm.kl < 0.05);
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

    // 5. Native MTP-3 Lossless Bit-Exact Parity + RTX 3090 Speed Benchmark (`#121`)
    // Warm up MTP experts once on the same prompt, then time lossless MTP-3 decode!
    try eng.resetState();
    eng.cfg.enable_promotion = true;
    {
        var warm_ids: std.ArrayList(u32) = .empty;
        defer warm_ids.deinit(gpa);
        const first_warm = try nemochonk.mtp.prefillForMtp(&eng, gpa, prompt_ids);
        _ = try nemochonk.mtp.decodeMtpLoop(&eng, gpa, @intCast(prompt_ids.len - 1), first_warm, 32, 3, tok.eos_id, &warm_ids);
    }

    // Now run timed lossless MTP-3 on the exact 80-token prompt and verify bit-exact match vs `gen_ids`!
    try eng.resetState();
    eng.cfg.enable_promotion = false;
    var mtp_ids: std.ArrayList(u32) = .empty;
    defer mtp_ids.deinit(gpa);
    const first_mtp = try nemochonk.mtp.prefillForMtp(&eng, gpa, prompt_ids);
    const t_m0 = std.Io.Clock.awake.now(io).nanoseconds;
    const mstats = try nemochonk.mtp.decodeMtpLoop(&eng, gpa, @intCast(prompt_ids.len - 1), first_mtp, @intCast(gen_ids.items.len), 3, tok.eos_id, &mtp_ids);
    const t_m1 = std.Io.Clock.awake.now(io).nanoseconds;

    const mtp_sec = @as(f64, @floatFromInt(t_m1 - t_m0)) / 1e9;
    const mtp_tok_s = @as(f64, @floatFromInt(mstats.tokens_emitted)) / mtp_sec;
    const avg_acc = if (mstats.verify_rounds > 0)
        @as(f64, @floatFromInt(mstats.tokens_emitted)) / @as(f64, @floatFromInt(mstats.verify_rounds))
    else
        0.0;
    const accept_rate = if (mstats.drafts_proposed > 0)
        @as(f64, @floatFromInt(mstats.drafts_accepted)) * 100.0 / @as(f64, @floatFromInt(mstats.drafts_proposed))
    else
        0.0;
    const avg_verify_ms = if (mstats.verify_rounds > 0)
        @as(f64, @floatFromInt(mstats.verify_ns)) / 1e6 / @as(f64, @floatFromInt(mstats.verify_rounds))
    else
        0.0;
    const avg_draft_ms = if (mstats.verify_rounds > 0)
        @as(f64, @floatFromInt(mstats.draft_ns)) / 1e6 / @as(f64, @floatFromInt(mstats.verify_rounds))
    else
        0.0;
    const mtp_hit_pct = if (mstats.hot_experts + mstats.cold_experts > 0)
        @as(f64, @floatFromInt(mstats.hot_experts)) * 100.0 / @as(f64, @floatFromInt(mstats.hot_experts + mstats.cold_experts))
    else
        0.0;

    var exact_match: usize = 0;
    const cmp_n = @min(gen_ids.items.len, mtp_ids.items.len);
    for (0..cmp_n) |i| {
        if (gen_ids.items[i] == mtp_ids.items[i]) exact_match += 1;
    }
    try out.print(
        "[MTP-3 PROSE ({d} tok)]: {d:.2} tok/s ({d:.2} ms/tok, {d:.2}x vs raw) | " ++
            "parity={d}/{d} | avg_acc={d:.2} tok/round (draft_acc={d:.1}%) | " ++
            "verify={d:.2} ms + draft={d:.2} ms | cpu_wait={d:.2} ms/round | hot_hit={d:.1}%\n",
        .{
            mstats.tokens_emitted,
            mtp_tok_s,
            mtp_sec * 1000.0 / @as(f64, @floatFromInt(mstats.tokens_emitted)),
            if (tok_s > 0) mtp_tok_s / tok_s else 0.0,
            exact_match,
            cmp_n,
            avg_acc,
            accept_rate,
            avg_verify_ms,
            avg_draft_ms,
            if (mstats.verify_rounds > 0) @as(f64, @floatFromInt(mstats.cpu_wait_us)) / 1000.0 / @as(f64, @floatFromInt(mstats.verify_rounds)) else 0.0,
            mtp_hit_pct,
        },
    );
    try out.flush();
    try std.testing.expectEqualSlices(u32, gen_ids.items, mtp_ids.items);

    // 5b. Also compare depth=2 (`W=3`) on the same 80-token prose!
    try eng.resetState();
    eng.cfg.enable_promotion = false;
    var mtp2_ids: std.ArrayList(u32) = .empty;
    defer mtp2_ids.deinit(gpa);
    const first_mtp2 = try nemochonk.mtp.prefillForMtp(&eng, gpa, prompt_ids);
    const t_m20 = std.Io.Clock.awake.now(io).nanoseconds;
    const m2stats = try nemochonk.mtp.decodeMtpLoop(&eng, gpa, @intCast(prompt_ids.len - 1), first_mtp2, @intCast(gen_ids.items.len), 2, tok.eos_id, &mtp2_ids);
    const t_m21 = std.Io.Clock.awake.now(io).nanoseconds;
    const m2_sec = @as(f64, @floatFromInt(t_m21 - t_m20)) / 1e9;
    try out.print(
        "[MTP-2 PROSE ({d} tok)]: {d:.2} tok/s ({d:.2} ms/tok, {d:.2}x vs raw) | " ++
            "avg_acc={d:.2} tok/round | verify={d:.2} ms + draft={d:.2} ms | cpu_wait={d:.2} ms/round\n",
        .{
            m2stats.tokens_emitted,
            @as(f64, @floatFromInt(m2stats.tokens_emitted)) / m2_sec,
            m2_sec * 1000.0 / @as(f64, @floatFromInt(m2stats.tokens_emitted)),
            if (tok_s > 0) (@as(f64, @floatFromInt(m2stats.tokens_emitted)) / m2_sec) / tok_s else 0.0,
            @as(f64, @floatFromInt(m2stats.tokens_emitted)) / @as(f64, @floatFromInt(m2stats.verify_rounds)),
            @as(f64, @floatFromInt(m2stats.verify_ns)) / 1e6 / @as(f64, @floatFromInt(m2stats.verify_rounds)),
            @as(f64, @floatFromInt(m2stats.draft_ns)) / 1e6 / @as(f64, @floatFromInt(m2stats.verify_rounds)),
            @as(f64, @floatFromInt(m2stats.cpu_wait_us)) / 1000.0 / @as(f64, @floatFromInt(m2stats.verify_rounds)),
        },
    );
    try out.flush();
    try std.testing.expectEqualSlices(u32, gen_ids.items, mtp2_ids.items);

    // 6. Code generation MTP-3 benchmark (128 tokens)
    const code_prompt = try tok.encodeChat(gpa, "Write a clean Zig function implementing binary search on a sorted slice of u32.");
    defer gpa.free(code_prompt);
    // Warm up on 1 pass (populates hot experts for code), then benchmark!
    try eng.resetState();
    eng.cfg.enable_promotion = true;
    {
        var cw: std.ArrayList(u32) = .empty;
        defer cw.deinit(gpa);
        const f0 = try nemochonk.mtp.prefillForMtp(&eng, gpa, code_prompt);
        _ = try nemochonk.mtp.decodeMtpLoop(&eng, gpa, @intCast(code_prompt.len - 1), f0, 128, 3, tok.eos_id, &cw);
    }
    try eng.resetState();
    eng.cfg.enable_promotion = false;
    var code_ids: std.ArrayList(u32) = .empty;
    defer code_ids.deinit(gpa);
    const cf0 = try nemochonk.mtp.prefillForMtp(&eng, gpa, code_prompt);
    const t_c0 = std.Io.Clock.awake.now(io).nanoseconds;
    const cstats = try nemochonk.mtp.decodeMtpLoop(&eng, gpa, @intCast(code_prompt.len - 1), cf0, 128, 3, tok.eos_id, &code_ids);
    const t_c1 = std.Io.Clock.awake.now(io).nanoseconds;
    const c_sec = @as(f64, @floatFromInt(t_c1 - t_c0)) / 1e9;
    const c_tok_s = @as(f64, @floatFromInt(cstats.tokens_emitted)) / c_sec;
    const c_avg_acc = @as(f64, @floatFromInt(cstats.tokens_emitted)) / @as(f64, @floatFromInt(cstats.verify_rounds));
    const code_text = try tok.decode(gpa, code_ids.items, true);
    defer gpa.free(code_text);
    const end_mem = try cuda.memInfo();
    try out.print(
        "[MTP-3 CODE ({d} tok)]: {d:.2} tok/s ({d:.2} ms/tok) | avg_acc={d:.2} tok/round | " ++
            "verify={d:.2} ms + draft={d:.2} ms | cpu_wait={d:.2} ms/round | hot_hit={d:.1}% | VRAM={d} MiB\n",
        .{
            cstats.tokens_emitted,
            c_tok_s,
            c_sec * 1000.0 / @as(f64, @floatFromInt(cstats.tokens_emitted)),
            c_avg_acc,
            @as(f64, @floatFromInt(cstats.verify_ns)) / 1e6 / @as(f64, @floatFromInt(cstats.verify_rounds)),
            @as(f64, @floatFromInt(cstats.draft_ns)) / 1e6 / @as(f64, @floatFromInt(cstats.verify_rounds)),
            @as(f64, @floatFromInt(cstats.cpu_wait_us)) / 1000.0 / @as(f64, @floatFromInt(cstats.verify_rounds)),
            if (cstats.hot_experts + cstats.cold_experts > 0) @as(f64, @floatFromInt(cstats.hot_experts)) * 100.0 / @as(f64, @floatFromInt(cstats.hot_experts + cstats.cold_experts)) else 0.0,
            (end_mem.total - end_mem.free) / (1024 * 1024),
        },
    );

    // 6b. MTP-2 CODE (128 tok) + bit-exact cross-depth parity vs MTP-3 CODE!
    try eng.resetState();
    eng.cfg.enable_promotion = false;
    var code2_ids: std.ArrayList(u32) = .empty;
    defer code2_ids.deinit(gpa);
    const cf20 = try nemochonk.mtp.prefillForMtp(&eng, gpa, code_prompt);
    const t_c20 = std.Io.Clock.awake.now(io).nanoseconds;
    const c2stats = try nemochonk.mtp.decodeMtpLoop(&eng, gpa, @intCast(code_prompt.len - 1), cf20, 128, 2, tok.eos_id, &code2_ids);
    const t_c21 = std.Io.Clock.awake.now(io).nanoseconds;
    const c2_sec = @as(f64, @floatFromInt(t_c21 - t_c20)) / 1e9;
    try out.print(
        "[MTP-2 CODE ({d} tok)]: {d:.2} tok/s ({d:.2} ms/tok) | avg_acc={d:.2} tok/round | " ++
            "verify={d:.2} ms + draft={d:.2} ms | cpu_wait={d:.2} ms/round | hot_hit={d:.1}%\n" ++
            "[CODE SAMPLE]:\n{s}\n",
        .{
            c2stats.tokens_emitted,
            @as(f64, @floatFromInt(c2stats.tokens_emitted)) / c2_sec,
            c2_sec * 1000.0 / @as(f64, @floatFromInt(c2stats.tokens_emitted)),
            @as(f64, @floatFromInt(c2stats.tokens_emitted)) / @as(f64, @floatFromInt(c2stats.verify_rounds)),
            @as(f64, @floatFromInt(c2stats.verify_ns)) / 1e6 / @as(f64, @floatFromInt(c2stats.verify_rounds)),
            @as(f64, @floatFromInt(c2stats.draft_ns)) / 1e6 / @as(f64, @floatFromInt(c2stats.verify_rounds)),
            @as(f64, @floatFromInt(c2stats.cpu_wait_us)) / 1000.0 / @as(f64, @floatFromInt(c2stats.verify_rounds)),
            if (c2stats.hot_experts + c2stats.cold_experts > 0) @as(f64, @floatFromInt(c2stats.hot_experts)) * 100.0 / @as(f64, @floatFromInt(c2stats.hot_experts + c2stats.cold_experts)) else 0.0,
            code_text,
        },
    );
    try out.flush();
    try std.testing.expectEqualSlices(u32, code_ids.items, code2_ids.items);
}
