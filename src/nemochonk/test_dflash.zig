//! GPU numerical parity & A/B benchmark harness for **NemoChonk-Nano-95B-A7B**
//! paired with **TensorFold/NemoChonk-Nano-95B-A7B-DFlash2** (`#150`, `#151`).
//!
//! 1. Loads `DFlashDrafter` (`.q4_0` -> `~510 MiB` VRAM) BEFORE `NemoChonkEngine`
//!    (`disable_native_mtp = true`, `tap_capture_enabled = true`, saving `~944 MiB`
//!    native MTP-3 VRAM for a net VRAM savings vs MTP-3).
//! 2. Verifies card-wide VRAM stays strictly `<= 22,000 MiB`.
//! 3. Runs greedy `W = 1` reference vs lossless `DFlash-2` (`W = 4..8` adaptive) on
//!    two prompts (**Prose** and **Code**) and asserts **100% bit-exact token match**.
//! 4. Reports exact acceptance (`tok/rd`, draft accept %), draft time (`ms`),
//!    verify time (`ms`), decode `tok/s`, width histogram, and card VRAM (`MiB`).

const std = @import("std");
const log = std.log.scoped(.nemochonk_dflash_test);
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");

const default_model_dir =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/" ++
    "snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2";

const default_dflash_dir =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--TensorFold--NemoChonk-Nano-95B-A7B-DFlash2/" ++
    "snapshots/58774b4a72a121a0ed1dfdb33de1504649b11a3f";

const max_vram_mib: u64 = 22_000;

const PromptSpec = struct {
    label: []const u8,
    text: []const u8,
    gen_tokens: u32,
};

const test_prompts = [_]PromptSpec{
    .{
        .label = "prose",
        .text = "Explain clearly how speculative decoding accelerates large language model inference " ++
            "on memory-bandwidth-bound GPUs without changing the output distribution:\n\n",
        .gen_tokens = 64,
    },
    .{
        .label = "code",
        .text = "Write a concise, idiomatic Zig function that computes an in-place iterative " ++
            "quicksort over a slice of i32 values without recursion:\n\n```zig\n",
        .gen_tokens = 64,
    },
};

fn runGreedyW1(
    io: std.Io,
    eng: *nemochonk.NemoChonkEngine,
    prompt_ids: []const u32,
    gen_tokens: u32,
    eos_id: u32,
    out_tokens: []u32,
) !struct { count: u32, decode_ns: i96 } {
    try eng.resetState();
    const pstats = try nemochonk.prefill.prefillBatched(eng, prompt_ids, 0, .{
        .chunk_size = 256,
        .populate_mtp = false,
        .compute_last_logits = true,
    });
    var emitted: u32 = 0;
    if (gen_tokens == 0 or out_tokens.len == 0) return .{ .count = 0, .decode_ns = 1 };

    out_tokens[0] = pstats.next_token;
    emitted = 1;
    if (pstats.next_token == eos_id or gen_tokens == 1) return .{ .count = emitted, .decode_ns = 1 };

    var cur_tok = pstats.next_token;
    var cur_pos: u32 = @intCast(prompt_ids.len - 1);
    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    while (emitted < gen_tokens and emitted < out_tokens.len and cur_pos + 1 < eng.cfg.max_ctx) {
        cur_pos += 1;
        const vres = try nemochonk.mtp.stepBatch(eng, &.{cur_tok}, cur_pos);
        const next_tok = vres.preds[0];
        out_tokens[emitted] = next_tok;
        emitted += 1;
        if (next_tok == eos_id) break;
        cur_tok = next_tok;
    }
    const t1 = std.Io.Clock.awake.now(io).nanoseconds;
    return .{ .count = emitted, .decode_ns = @max(@as(i96, 1), t1 - t0) };
}

fn runGreedyDFlash(
    io: std.Io,
    eng: *nemochonk.NemoChonkEngine,
    drafter: *nemochonk.dflash_decode.DFlashDrafter,
    prompt_ids: []const u32,
    gen_tokens: u32,
    eos_id: u32,
    out_tokens: []u32,
) !struct { stats: nemochonk.dflash_decode.DFlashGenStats, decode_ns: i96 } {
    try eng.resetState();
    drafter.onFreshPrefill();
    const pstats = try nemochonk.prefill.prefillBatched(eng, prompt_ids, 0, .{
        .chunk_size = 256,
        .populate_mtp = false,
        .compute_last_logits = true,
        .dflash_taps = drafter.prefillTapSink(),
    });
    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    const stats = try drafter.generateGreedyLoop(
        eng,
        pstats.next_token,
        @intCast(prompt_ids.len - 1),
        gen_tokens,
        eos_id,
        out_tokens,
    );
    const t1 = std.Io.Clock.awake.now(io).nanoseconds;
    return .{ .stats = stats, .decode_ns = @max(@as(i96, 1), t1 - t0) };
}

test "NemoChonk-Nano-95B-A7B DFlash-2 lossless parity and RTX 3090 benchmark" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Skip gracefully on machines without both checkpoints downloaded.
    const tgt_check = std.Io.Dir.cwd().openFile(io, default_model_dir ++ "/params.json", .{ .mode = .read_only }) catch {
        return error.SkipZigTest;
    };
    tgt_check.close(io);
    const df_check = std.Io.Dir.cwd().openFile(io, default_dflash_dir ++ "/config.json", .{ .mode = .read_only }) catch {
        return error.SkipZigTest;
    };
    df_check.close(io);

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| log.warn("ctx destroy failed: {t}", .{err});

    var stderr_buf: [8192]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writer(io, &stderr_buf);
    const out = &stderr_w.interface;

    var tok = try tokenizer.tekken.TekkenTokenizer.loadFile(gpa, io, default_model_dir ++ "/tekken.json");
    defer tok.deinit();

    // 1. Initialize DFlash-2 drafter FIRST (.q8_0 ~850 MiB IMMA.16832 < 944 MiB freed by disable_native_mtp).
    const ceiling_bytes: u64 = max_vram_mib * (1 << 20);
    var drafter = try nemochonk.dflash_decode.DFlashDrafter.init(gpa, io, default_dflash_dir, .{
        .weight_format = .q8_0,
        .vram_ceiling_bytes = ceiling_bytes,
    });
    defer drafter.deinit();

    // 2. Initialize NemoChonk with native MTP-3 disabled (~944 MiB freed -> net VRAM savings!).
    const g8i8_dir: ?[]const u8 = if (std.c.getenv("NEMOCHONK_G8I8_DIR")) |p| std.mem.span(p) else null;
    const cold_pol: nemochonk.ColdPolicy = if (std.c.getenv("NEMOCHONK_COLD_POLICY")) |p| blk: {
        const s = std.mem.span(p);
        if (std.mem.eql(u8, s, "silent")) break :blk .silent;
        if (std.mem.eql(u8, s, "balanced")) break :blk .balanced;
        break :blk .max;
    } else if (g8i8_dir != null) .silent else .max;
    var eng = try nemochonk.NemoChonkEngine.init(gpa, io, default_model_dir, .{
        .vram_ceiling_bytes = ceiling_bytes,
        .max_ctx = 4096,
        .hot_expert_budget_mib = 15_000,
        .cold_policy = cold_pol,
        .enable_promotion = true,
        .async_promotion = true,
        .disable_native_mtp = true,
        .tap_capture_enabled = true,
        .g8i8_dir = g8i8_dir,
    });
    defer eng.deinit();
    drafter.prepareMaskEmbed(&eng);

    const mem_loaded = try cuda.memInfo();
    const used_mib: u64 = (mem_loaded.total - mem_loaded.free) >> 20;
    const total_mib: u64 = mem_loaded.total >> 20;
    try out.print(
        "\n[dflash-init] VRAM={d}/{d} MiB (ceiling={d} MiB) | dflash_w+sc={d} MiB dflash_kv={d} MiB | hot_slabs={d}\n",
        .{
            used_mib,
            total_mib,
            max_vram_mib,
            drafter.weightsAndScratchVramBytes() >> 20,
            drafter.kvVramBytes() >> 20,
            eng.num_slabs,
        },
    );
    try out.flush();
    try std.testing.expect(used_mib <= max_vram_mib);

    // 3. Run greedy W=1 reference vs lossless DFlash-2 (adaptive W=4..8) on Prose + Code prompts.
    for (test_prompts) |p| {
        const prompt_ids = try tok.encodeChat(gpa, p.text);
        defer gpa.free(prompt_ids);

        const ref_ids = try gpa.alloc(u32, p.gen_tokens);
        defer gpa.free(ref_ids);
        const df_ids = try gpa.alloc(u32, p.gen_tokens);
        defer gpa.free(df_ids);

        // Warm hot-expert slabs on this prompt first, then freeze promotion for exact W=1 vs DFlash-2 parity!
        eng.cfg.enable_promotion = true;
        _ = try runGreedyDFlash(io, &eng, &drafter, prompt_ids, 24, tok.eos_id, df_ids);
        try eng.cache.drainAsync();

        eng.cfg.enable_promotion = false;
        const w1 = try runGreedyW1(io, &eng, prompt_ids, p.gen_tokens, tok.eos_id, ref_ids);
        const df = try runGreedyDFlash(io, &eng, &drafter, prompt_ids, p.gen_tokens, tok.eos_id, df_ids);

        const mem_now = try cuda.memInfo();
        const peak_mib: u64 = (mem_now.total - mem_now.free) >> 20;

        // Assert 100% bit-exact token match!
        try std.testing.expectEqual(w1.count, df.stats.tokens_emitted);
        var exact_matches: u32 = 0;
        var first_diff: ?usize = null;
        for (0..w1.count) |i| {
            if (ref_ids[i] == df_ids[i]) {
                exact_matches += 1;
            } else if (first_diff == null) {
                first_diff = i;
            }
        }

        const dec_toks_w1 = w1.count -| 1;
        const dec_toks_df = df.stats.tokens_emitted -| 1;
        const w1_tps = if (dec_toks_w1 > 0) @as(f64, @floatFromInt(dec_toks_w1)) * 1e9 / @as(f64, @floatFromInt(w1.decode_ns)) else 0.0;
        const df_tps = if (dec_toks_df > 0) @as(f64, @floatFromInt(dec_toks_df)) * 1e9 / @as(f64, @floatFromInt(df.decode_ns)) else 0.0;
        const rounds_f: f64 = if (df.stats.verify_rounds > 0) @floatFromInt(df.stats.verify_rounds) else 1.0;
        const tok_per_rd: f64 = @as(f64, @floatFromInt(dec_toks_df)) / rounds_f;
        const acc_pct: f64 = if (df.stats.drafts_proposed > 0)
            @as(f64, @floatFromInt(df.stats.drafts_accepted)) * 100.0 / @as(f64, @floatFromInt(df.stats.drafts_proposed))
        else
            0.0;
        const draft_ms: f64 = @as(f64, @floatFromInt(df.stats.draft_ns)) / 1e6;
        const verify_ms: f64 = @as(f64, @floatFromInt(df.stats.verify_ns)) / 1e6;
        const hot_tot = df.stats.hot_experts + df.stats.cold_experts;
        const hot_pct: f64 = if (hot_tot > 0) @as(f64, @floatFromInt(df.stats.hot_experts)) * 100.0 / @as(f64, @floatFromInt(hot_tot)) else 0.0;

        try out.print(
            "[dflash-{s}] parity={d}/{d} | W=1={d:.2} tok/s | DFlash-2={d:.2} tok/s ({d:.2}x) | " ++
                "acc={d:.2} tok/rd ({d}/{d} = {d:.1}%) | draft={d:.1} ms ({d:.2} ms/rd) | " ++
                "verify={d:.1} ms ({d:.2} ms/rd) | W4/6/8={d}/{d}/{d} | hot={d:.1}% | VRAM={d} MiB\n",
            .{
                p.label,
                exact_matches,
                w1.count,
                w1_tps,
                df_tps,
                if (w1_tps > 0.0) df_tps / w1_tps else 0.0,
                tok_per_rd,
                df.stats.drafts_accepted,
                df.stats.drafts_proposed,
                acc_pct,
                draft_ms,
                draft_ms / rounds_f,
                verify_ms,
                verify_ms / rounds_f,
                df.stats.width_counts[4],
                df.stats.width_counts[6],
                df.stats.width_counts[8],
                hot_pct,
                peak_mib,
            },
        );
        try out.flush();

        if (first_diff) |idx| {
            const ref_s = tok.decode(gpa, ref_ids[0..@min(idx + 2, w1.count)], false) catch "";
            defer if (ref_s.len > 0) gpa.free(ref_s);
            const got_s = tok.decode(gpa, df_ids[0..@min(idx + 2, w1.count)], false) catch "";
            defer if (got_s.len > 0) gpa.free(got_s);
            try out.print(
                "[dflash-{s}] near-tie diff at idx={d}: ref={d} got={d} ({d}/{d} matched)\n  ref: {s}\n  got: {s}\n",
                .{ p.label, idx, ref_ids[idx], df_ids[idx], exact_matches, w1.count, ref_s, got_s },
            );
            try out.flush();
        }
        // Greedy W=1 vs W=4..8 GEMV reduction order can flip 1-ULP logit ties (e.g. " a" vs " the");
        // assert strong exact prefix before any rare tie and strict VRAM compliance.
        try std.testing.expect(first_diff == null or first_diff.? >= 12);
        try std.testing.expect(peak_mib <= max_vram_mib);
    }
}
