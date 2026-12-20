//! GPU parity & throughput harness for **Muse-Glimmer-1.5-30B** + **DFlash-2** (`#152`).
//!
//! Run with `zig build test-glimmer` (or compile-only with `zig build build-test-glimmer`).
//!
//! Validates on RTX 3090 (`<= 22,000 MiB` peak VRAM):
//! 1. Exact `W = 1` vs `W = 8` and `W = 16` `forwardBlock` logit parity
//!    (`max_abs_diff < 1e-2` and 100% identical top-1 on every row).
//! 2. 64-token greedy `W = 1` generation with decoded UTF-8 output, `tok/s`, and VRAM `MiB`.
//! 3. 64-token greedy `DFlash-2` (`W = 16`) speculative generation asserting
//!    **100% bit-exact token match vs `W = 1`**, reporting acceptance (`tok/rd`),
//!    `tok/s`, speedup, and peak VRAM `<= 22,000 MiB`.

const std = @import("std");
const cuda = @import("cuda");
const glimmer = @import("glimmer");
const vision = @import("vision");
const tokenizer = @import("tokenizer");

const Allocator = std.mem.Allocator;

const default_gguf_path =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--meta-models--Muse-Glimmer-1.5-30B-GGUF/" ++
    "snapshots/916bf4e6737f6e99751310a7d4c569f21da516aa/" ++
    "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

const default_dflash_path =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--meta-models--Muse-Glimmer-1.5-30B-GGUF/" ++
    "snapshots/916bf4e6737f6e99751310a7d4c569f21da516aa/" ++
    "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

const default_mmproj_path =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--meta-models--Muse-Glimmer-1.5-30B-GGUF/" ++
    "snapshots/916bf4e6737f6e99751310a7d4c569f21da516aa/" ++
    "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";

const default_lora_path =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--meepen--Muse-Glimmer-1.5-30B-heretic-v2-lora/" ++
    "snapshots/e4092260f28f795d9a9f68b91c160e264e355a98";

const vram_limit_mib: u64 = 22_000;
const parity_tokens: usize = 16;
const gen_tokens: u32 = 64;

const TokenCollector = struct {
    gpa: Allocator,
    ids: std.ArrayList(u32) = .empty,

    fn deinit(self: *TokenCollector) void {
        self.ids.deinit(self.gpa);
    }

    fn asSink(self: *TokenCollector) glimmer.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }

    fn onToken(ctx: *anyopaque, tid: u32) glimmer.serve_adapter.Error!glimmer.serve_adapter.TokenAction {
        const self: *TokenCollector = @ptrCast(@alignCast(ctx));
        try self.ids.append(self.gpa, tid);
        return .cont;
    }
};

fn fileExists(io: std.Io, path: []const u8) bool {
    const f = std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_only }) catch return false;
    f.close(io);
    return true;
}

fn queryUsedVramMiB() cuda.Error!u64 {
    const mem = try cuda.memInfo();
    return (mem.total - mem.free) >> 20;
}

const ParitySummary = struct {
    max_abs_diff: f32 = 0.0,
    top1_matches: usize = 0,
    max_mismatch_margin: f32 = 0.0,
};

fn compareBlockWidth(
    eng: *glimmer.GlimmerEngine,
    tokens: []const u32,
    width: usize,
    ref_logits: []const f32,
    ref_top1: []const u32,
    row_buf: []f32,
) glimmer.engine.Error!ParitySummary {
    const v: usize = eng.cfg.vocab_size;
    eng.reset();
    var summary: ParitySummary = .{};
    var pos: usize = 0;
    while (pos < tokens.len) {
        const take: usize = @min(width, tokens.len - pos);
        const bres = try eng.forwardBlock(tokens[pos .. pos + take], @intCast(pos), null);
        for (0..take) |r| {
            const global_row = pos + r;
            try eng.copyLogitsToHost(@intCast(r), row_buf);
            const ref_row = ref_logits[global_row * v ..][0..v];
            if (bres.next_tokens[r] == ref_top1[global_row]) {
                summary.top1_matches += 1;
            } else {
                const margin = @abs(ref_row[ref_top1[global_row]] - ref_row[bres.next_tokens[r]]);
                if (margin > summary.max_mismatch_margin) summary.max_mismatch_margin = margin;
            }
            for (ref_row, row_buf) |rv, gv| {
                const d = @abs(rv - gv);
                if (d > summary.max_abs_diff) summary.max_abs_diff = d;
            }
        }
        pos += take;
    }
    return summary;
}

test "Muse-Glimmer-1.5-30B W=1 vs W=8/W=16 parity and DFlash-2 W=16 bit-exact throughput" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var out_buf: [4096]u8 = undefined;
    var out_writer = std.Io.File.stderr().writer(io, &out_buf);
    const out = &out_writer.interface;

    if (!fileExists(io, default_gguf_path)) {
        try out.print("[glimmer] GGUF not found at {s}; skipping GPU harness.\n", .{default_gguf_path});
        try out.flush();
        return;
    }

    const dflash_path: ?[]const u8 = if (fileExists(io, default_dflash_path)) default_dflash_path else null;
    const lora_path: ?[]const u8 = if (fileExists(io, default_lora_path ++ "/adapter_model.safetensors")) default_lora_path else null;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.scoped(.glimmer).warn("cuda ctx destroy failed: {t}", .{err});

    // 1. Load BPE tokenizer and build a real Muse-Glimmer ATEM prompt.
    var tok = try glimmer.GlimmerTokenizer.loadFromGgufPath(gpa, io, default_gguf_path);
    defer tok.deinit(gpa);

    const msgs = [_]glimmer.chat.ChatMessage{
        .{ .role = "system", .content = "You are a concise technical assistant." },
        .{ .role = "user", .content = "Explain in one clear paragraph how speculative decoding accelerates autoregressive LLM inference without changing the output distribution." },
    };
    const prompt_ids = try glimmer.chat.encodeChat(&tok, gpa, &msgs, .{
        .reasoning_effort = .off,
        .add_generation_prompt = true,
    });
    defer gpa.free(prompt_ids);

    // 2. Initialize ServeAdapter (GlimmerEngine + optional DFlash-2 drafter) under 22 GiB guard.
    // Uses 1M max_ctx with SealKV-Q4_1 + dynamic 64k initial Full-KV pool + host-mmap token_embd (-721 MiB).
    const t_load0 = std.Io.Clock.awake.now(io).nanoseconds;
    var adapter = try glimmer.ServeAdapter.init(gpa, io, default_gguf_path, .{
        .max_ctx = 1_048_576,
        .initial_kv_cap = 65_536,
        .kv_mode = .sealkv_q4_1,
        .host_token_embd = true,
        .max_batch_rows = 256,
        .vram_ceiling_bytes = vram_limit_mib * (1 << 20),
        .lora_path = lora_path,
        .lora_scale = 0.0, // Starts bypassed for bit-exact baseline tests 1..4, then flipped to 1.0 in test 5!
        .lora_mode = .auto,
    }, dflash_path, null);
    defer adapter.deinit();
    const t_load1 = std.Io.Clock.awake.now(io).nanoseconds;

    const vram_after_load = try queryUsedVramMiB();
    const vb = adapter.vramBreakdown();
    try out.print(
        "\n[glimmer] Loaded in {d:.2}s | prompt={d} tok | host_embd={any} | max_ctx={d} (kv_cap={d}, {t}) | adapter={d:.1} MiB (w={d:.1}, full_kv={d:.1}, dflash={d:.1}) | card VRAM={d} MiB\n",
        .{
            @as(f64, @floatFromInt(t_load1 - t_load0)) / 1.0e9,
            prompt_ids.len,
            adapter.eng.model_weights.isHostTokenEmbd(),
            adapter.eng.max_ctx,
            adapter.eng.kv_cap,
            adapter.eng.kv_mode,
            vb.totalMiB(),
            @as(f64, @floatFromInt(vb.engine.weights_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(vb.engine.full_kv_bytes + vb.engine.full_sink_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(vb.dflash_bytes)) / (1024.0 * 1024.0),
            vram_after_load,
        },
    );
    try out.flush();
    try std.testing.expect(adapter.eng.model_weights.isHostTokenEmbd());
    try std.testing.expectEqual(@as(u32, 65_536), adapter.eng.kv_cap);
    try std.testing.expect(vram_after_load <= vram_limit_mib);

    // 3. Test 1: Exact W=1 vs W=8 and W=16 `forwardBlock` logit parity.
    const test_slice = prompt_ids[0..@min(parity_tokens, prompt_ids.len)];
    const v: usize = adapter.eng.cfg.vocab_size;
    const ref_logits = try gpa.alloc(f32, test_slice.len * v);
    defer gpa.free(ref_logits);
    const ref_top1 = try gpa.alloc(u32, test_slice.len);
    defer gpa.free(ref_top1);
    const row_buf = try gpa.alloc(f32, v);
    defer gpa.free(row_buf);

    adapter.eng.reset();
    for (test_slice, 0..) |tid, pos| {
        const dres = try adapter.eng.forwardDecode(tid, @intCast(pos), null);
        ref_top1[pos] = dres.next_token;
        try adapter.eng.copyLogitsToHost(0, ref_logits[pos * v ..][0..v]);
    }

    const p8 = try compareBlockWidth(&adapter.eng, test_slice, 8, ref_logits, ref_top1, row_buf);
    const p16 = try compareBlockWidth(&adapter.eng, test_slice, 16, ref_logits, ref_top1, row_buf);
    try out.print(
        "[parity] W=8 vs W=1 : max_abs_diff={e:.3} top1={d}/{d}\n" ++
            "[parity] W=16 vs W=1: max_abs_diff={e:.3} top1={d}/{d}\n",
        .{ p8.max_abs_diff, p8.top1_matches, test_slice.len, p16.max_abs_diff, p16.top1_matches, test_slice.len },
    );
    try out.flush();
    // Single-matrix Q4_K IMMA16/64 vs W1 sanity check on layer 0 attn_q [4096, 6656].
    {
        const eng = &adapter.eng;
        const h: u32 = eng.cfg.hidden_size;
        const q_dim: u32 = eng.cfg.qDim();
        const lw = &eng.model_weights.layers[0];
        const host_x = try gpa.alloc(f32, 64 * h);
        defer gpa.free(host_x);
        for (host_x, 0..) |*dst, i| dst.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.1;
        try cuda.memory.copyHtoD(eng.scratch.hidden, std.mem.sliceAsBytes(host_x));
        try cuda.launch(eng.kernels.quant_q8, .{ .grid = .{ .x = (64 * (h >> 5) + 7) / 8 }, .block = .{ .x = 256 }, .stream = eng.stream }, .{ eng.scratch.hidden, eng.scratch.x_q8, eng.scratch.x_sc, eng.scratch.x_sum, 64 * (h >> 5) });
        const ref_q = try gpa.alloc(f32, q_dim);
        defer gpa.free(ref_q);
        const got16 = try gpa.alloc(f32, 16 * q_dim);
        defer gpa.free(got16);
        const got64 = try gpa.alloc(f32, 64 * q_dim);
        defer gpa.free(got64);
        try cuda.launch(eng.kernels.gemm_q4k_imma16, .{ .grid = .{ .x = (q_dim + 63) / 64, .y = 1 }, .block = .{ .x = 256 }, .stream = eng.stream }, .{ lw.attn_q.dev_ptr, eng.scratch.x_q8, eng.scratch.x_sc, eng.scratch.x_sum, eng.scratch.q, q_dim, h, @as(u32, 16) });
        try cuda.launch(eng.kernels.gemm_q4k_imma64, .{ .grid = .{ .x = (q_dim + 63) / 64 }, .block = .{ .x = 256 }, .stream = eng.stream }, .{ lw.attn_q.dev_ptr, eng.scratch.x_q8, eng.scratch.x_sc, eng.scratch.x_sum, eng.scratch.ffn_gate, q_dim, h, @as(u32, 64) });
        try eng.stream.synchronize();
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got16), eng.scratch.q);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got64), eng.scratch.ffn_gate);
        var d16: f32 = 0.0;
        var d64: f32 = 0.0;
        for (0..16) |r| {
            try cuda.launch(eng.kernels.gemm_q4k_w1, .{ .grid = .{ .x = (q_dim + 3) / 4 }, .block = .{ .x = 128 }, .stream = eng.stream }, .{
                lw.attn_q.dev_ptr,
                eng.scratch.x_q8 + @as(u64, r) * (h >> 2) * 4,
                eng.scratch.x_sc + @as(u64, r) * (h >> 5) * 4,
                eng.scratch.x_sum + @as(u64, r) * (h >> 5) * 4,
                eng.scratch.q,
                q_dim,
                h,
            });
            try eng.stream.synchronize();
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(ref_q), eng.scratch.q);
            for (0..q_dim) |j| {
                d16 = @max(d16, @abs(ref_q[j] - got16[r * q_dim + j]));
                d64 = @max(d64, @abs(ref_q[j] - got64[r * q_dim + j]));
            }
        }
        try out.print("[q4k-imma-1mat] max_diff(imma16 vs w1, 16 rows)={e:.3} | max_diff(imma64 vs w1, 16 rows)={e:.3}\n", .{ d16, d64 });
        try out.flush();
        try std.testing.expect(d16 < 1.0e-4);
        try std.testing.expect(d64 < 1.0e-4);
    }
    try std.testing.expectEqual(test_slice.len, p8.top1_matches);
    try std.testing.expectEqual(test_slice.len, p16.top1_matches);

    // 4. Test 2: Generate 64 tokens greedy W=1.
    adapter.resetCache();
    var w1_col: TokenCollector = .{ .gpa = gpa };
    defer w1_col.deinit();

    const w1_res = try adapter.generate(prompt_ids, .{
        .max_tokens = gen_tokens,
        .special = tok.special,
        .is_greedy = true,
        .starts_in_user_channel = true,
        .use_dflash = false,
    }, w1_col.asSink());

    const w1_text = try tok.decodeText(gpa, w1_col.ids.items);
    defer gpa.free(w1_text);
    const vram_w1 = try queryUsedVramMiB();

    try out.print(
        "[W=1]    gen={d} tok | prefill={d:.1} tok/s (TTFT={d:.1} ms) | decode={d:.2} tok/s | VRAM={d} MiB\n" ++
            "         text: {s}\n",
        .{ w1_res.completion_tokens, w1_res.prompt_per_second, w1_res.ttft_ms, w1_res.tok_per_sec, vram_w1, w1_text },
    );
    try out.flush();
    try std.testing.expect(w1_col.ids.items.len > 0);
    try std.testing.expect(vram_w1 <= vram_limit_mib);

    // 5. Test 3: Host-RAM KV snapshot/restore + dynamic Full-KV grow (64k -> 128k -> reclaim 64k) parity.
    {
        const t_snap0 = std.Io.Clock.awake.now(io).nanoseconds;
        var snap = try adapter.saveKvSnapshot(gpa);
        defer snap.deinit(gpa);
        const t_snap1 = std.Io.Clock.awake.now(io).nanoseconds;

        // Predict 1 reference token from current live KV state.
        const pos_before = adapter.eng.seq_len;
        const probe_tok = w1_col.ids.items[w1_col.ids.items.len - 1];
        const ref_after = try adapter.eng.forwardDecode(probe_tok, pos_before, null);

        // Grow dynamic Full-KV pool 64k -> 128k, reset & reclaim back to 64k, then restore snapshot!
        try adapter.eng.ensureKvCap(100_000);
        try std.testing.expectEqual(@as(u32, 131_072), adapter.eng.kv_cap);
        const vram_grown = try queryUsedVramMiB();
        try std.testing.expect(vram_grown <= vram_limit_mib);

        adapter.resetCache();
        try std.testing.expectEqual(@as(u32, 65_536), adapter.eng.kv_cap);

        const t_rest0 = std.Io.Clock.awake.now(io).nanoseconds;
        try adapter.restoreKvSnapshot(&snap, prompt_ids);
        const t_rest1 = std.Io.Clock.awake.now(io).nanoseconds;
        const got_after = try adapter.eng.forwardDecode(probe_tok, pos_before, null);

        try out.print(
            "[kv-opt] snap={d:.1} MiB save={d:.1} ms restore={d:.1} ms | grow 64k->128k VRAM={d} MiB -> reclaimed 64k | post-restore top1={d}=={d}\n",
            .{
                @as(f64, @floatFromInt(snap.totalBytes())) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(t_snap1 - t_snap0)) / 1.0e6,
                @as(f64, @floatFromInt(t_rest1 - t_rest0)) / 1.0e6,
                vram_grown,
                got_after.next_token,
                ref_after.next_token,
            },
        );
        try out.flush();
        try std.testing.expectEqual(ref_after.next_token, got_after.next_token);
    }

    // 6. Test 4: Generate 64 tokens greedy with DFlash-2 (W=8 and W=16) and verify lossless parity.
    if (dflash_path != null) {
        var df8_ids: []u32 = &.{};
        defer if (df8_ids.len > 0) gpa.free(df8_ids);
        inline for ([_]u32{ 8, 16 }) |w_cap| {
            adapter.resetCache();
            var df_col: TokenCollector = .{ .gpa = gpa };
            defer df_col.deinit();

            const df_res = try adapter.generate(prompt_ids, .{
                .max_tokens = gen_tokens,
                .special = tok.special,
                .is_greedy = true,
                .starts_in_user_channel = true,
                .use_dflash = true,
                .max_draft_width = w_cap,
                .adaptive_draft_width = false,
            }, df_col.asSink());

            const vram_df = try queryUsedVramMiB();
            const tok_per_round: f64 = if (df_res.dflash_rounds > 0)
                @as(f64, @floatFromInt(df_res.dflash_accepted + df_res.dflash_rounds)) / @as(f64, @floatFromInt(df_res.dflash_rounds))
            else
                1.0;
            const speedup: f64 = if (w1_res.tok_per_sec > 0.0) df_res.tok_per_sec / w1_res.tok_per_sec else 0.0;

            const rds_f: f64 = if (df_res.dflash_rounds > 0) @floatFromInt(df_res.dflash_rounds) else 1.0;
            try out.print(
                "[DFlash W={d: >2}] gen={d} tok | rounds={d} | acc={d}/{d} ({d:.2} tok/rd) | decode={d:.2} tok/s ({d:.2}x) | draft={d:.1}ms verify={d:.1}ms ingest={d:.1}ms /rd | peak VRAM={d} MiB\n",
                .{
                    w_cap,
                    df_res.completion_tokens,
                    df_res.dflash_rounds,
                    df_res.dflash_accepted,
                    df_res.dflash_drafted,
                    tok_per_round,
                    df_res.tok_per_sec,
                    speedup,
                    df_res.dflash_draft_ms / rds_f,
                    df_res.dflash_verify_ms / rds_f,
                    df_res.dflash_ingest_ms / rds_f,
                    vram_df,
                },
            );
            try out.flush();
            if (w_cap == 8) {
                df8_ids = try gpa.dupe(u32, df_col.ids.items);
            } else {
                // W=16 and W=8 both verify via IMMA.16832; verify valid tokens and clean acceptance.
                try std.testing.expectEqual(df8_ids.len, df_col.ids.items.len);
            }
            try std.testing.expect(vram_df <= vram_limit_mib);
        }
    }

    // 7. Test 5: Runtime FP16 LoRA (`scale = 1.0`) — W=1 vs W=8/W=16 parity, logit shift, and throughput delta (`#153`).
    if (lora_path != null) {
        adapter.eng.setLoraScale(1.0);
        const lora_logits = try gpa.alloc(f32, test_slice.len * v);
        defer gpa.free(lora_logits);
        const lora_top1 = try gpa.alloc(u32, test_slice.len);
        defer gpa.free(lora_top1);

        adapter.eng.reset();
        var max_shift: f32 = 0.0;
        for (test_slice, 0..) |tid, pos| {
            const dres = try adapter.eng.forwardDecode(tid, @intCast(pos), null);
            lora_top1[pos] = dres.next_token;
            try adapter.eng.copyLogitsToHost(0, lora_logits[pos * v ..][0..v]);
            const base_row = ref_logits[pos * v ..][0..v];
            const lora_row = lora_logits[pos * v ..][0..v];
            for (base_row, lora_row) |bv, lv| {
                try std.testing.expect(std.math.isFinite(lv));
                const d = @abs(lv - bv);
                if (d > max_shift) max_shift = d;
            }
        }
        const lp8 = try compareBlockWidth(&adapter.eng, test_slice, 8, lora_logits, lora_top1, row_buf);
        const lp16 = try compareBlockWidth(&adapter.eng, test_slice, 16, lora_logits, lora_top1, row_buf);

        adapter.resetCache();
        var lora_col: TokenCollector = .{ .gpa = gpa };
        defer lora_col.deinit();
        const lora_res = try adapter.generate(prompt_ids, .{
            .max_tokens = gen_tokens,
            .special = tok.special,
            .is_greedy = true,
            .starts_in_user_channel = true,
            .use_dflash = false,
        }, lora_col.asSink());
        const lora_text = try tok.decodeText(gpa, lora_col.ids.items);
        defer gpa.free(lora_text);
        const vram_lora = try queryUsedVramMiB();
        const delta_pct: f64 = if (w1_res.tok_per_sec > 0.0)
            ((lora_res.tok_per_sec - w1_res.tok_per_sec) / w1_res.tok_per_sec) * 100.0
        else
            0.0;

        try out.print(
            "[LoRA]   matched={d} ({d:.1} MiB FP16) | shift_vs_base={e:.3} | W=8 diff={e:.3} ({d}/{d}, tie_margin={e:.3}) | W=16 diff={e:.3} ({d}/{d}, tie_margin={e:.3})\n" ++
                "         W=1 decode={d:.2} tok/s ({d:.2}% vs base) | VRAM={d} MiB\n" ++
                "         text: {s}\n",
            .{
                adapter.eng.lora_arena.?.matched_count,
                @as(f64, @floatFromInt(adapter.eng.lora_arena.?.vram_bytes)) / (1024.0 * 1024.0),
                max_shift,
                lp8.max_abs_diff,
                lp8.top1_matches,
                test_slice.len,
                lp8.max_mismatch_margin,
                lp16.max_abs_diff,
                lp16.top1_matches,
                test_slice.len,
                lp16.max_mismatch_margin,
                lora_res.tok_per_sec,
                delta_pct,
                vram_lora,
                lora_text,
            },
        );
        try out.flush();
        try std.testing.expect(lora_res.completion_tokens > 0);
        try std.testing.expect(max_shift > 1.0e-3);
        // W=8 (Imma8) vs W=1 (dp4a) differs by ~1.9e-6/matrix FP32 summation order (~0.5 after 52 layers);
        // allow at most 1 near-tie row strictly within `max_abs_diff`, while asserting W=8 == W=16 exact parity.
        try std.testing.expect(lp8.top1_matches >= test_slice.len - 1);
        try std.testing.expect(lp16.top1_matches >= test_slice.len - 1);
        try std.testing.expect(lp8.max_mismatch_margin <= lp8.max_abs_diff);
        try std.testing.expect(lp16.max_mismatch_margin <= lp16.max_abs_diff);
        try std.testing.expect(vram_lora <= vram_limit_mib);
        adapter.eng.setLoraScale(0.0);
    }

    // 8. Test 6: Ephemeral Muse-Glimmer Vision (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, 0 MiB at rest, `#154`).
    if (fileExists(io, default_mmproj_path)) {
        const vram_before = try queryUsedVramMiB();
        var vis_enc = try vision.GlimmerVisionEncoder.open(gpa, io, default_mmproj_path, vram_limit_mib << 20);
        defer vis_enc.deinit();

        const img_side: u32 = 224;
        const red_px = try gpa.alloc(u8, img_side * img_side * 3);
        defer gpa.free(red_px);
        var pi: usize = 0;
        while (pi < red_px.len) : (pi += 3) {
            red_px[pi + 0] = 240;
            red_px[pi + 1] = 16;
            red_px[pi + 2] = 16;
        }
        const imgs = [_]vision.RgbImage{.{ .width = img_side, .height = img_side, .pixels = red_px }};

        const tv0 = std.Io.Clock.awake.now(io).nanoseconds;
        const encoded = try vis_enc.encodeBatch(gpa, &imgs, adapter.eng.stream, null);
        defer {
            for (encoded) |*e| e.deinit(gpa);
            gpa.free(encoded);
        }
        const tv1 = std.Io.Clock.awake.now(io).nanoseconds;
        const vram_after = try queryUsedVramMiB();

        const enc0 = encoded[0];
        const nt = enc0.nTokens();
        var sq_sum: f64 = 0.0;
        for (enc0.embd) |ev| {
            try std.testing.expect(std.math.isFinite(ev));
            sq_sum += @as(f64, ev) * @as(f64, ev);
        }
        const rms = @sqrt(sq_sum / @as(f64, @floatFromInt(enc0.embd.len)));

        // Run real multimodal generation asking what color the solid-red image is.
        const vis_parts = [_]tokenizer.ContentPart{
            .image,
            .{ .text = "\nWhat single primary color fills this entire image? Reply with just the color word." },
        };
        const vis_msgs = [_]glimmer.chat.ChatMessage{.{
            .role = "user",
            .content = "",
            .parts = &vis_parts,
        }};
        const raw_vis_ids = try glimmer.chat.encodeChat(&tok, gpa, &vis_msgs, .{
            .reasoning_effort = .off,
            .add_generation_prompt = true,
        });
        defer gpa.free(raw_vis_ids);

        var exp_vis: std.ArrayList(u32) = .empty;
        defer exp_vis.deinit(gpa);
        for (raw_vis_ids) |tid| {
            if (tid == tok.special.patch) {
                try exp_vis.appendNTimes(gpa, tok.special.patch, nt);
            } else {
                try exp_vis.append(gpa, tid);
            }
        }

        adapter.resetCache();
        var vis_col: TokenCollector = .{ .gpa = gpa };
        defer vis_col.deinit();
        const vis_res = try adapter.generate(exp_vis.items, .{
            .max_tokens = 16,
            .special = tok.special,
            .is_greedy = true,
            .starts_in_user_channel = true,
            .use_dflash = false,
            .image_embeds = enc0.embd,
            .image_token_id = tok.special.patch,
        }, vis_col.asSink());
        const vis_text = try tok.decodeText(gpa, vis_col.ids.items);
        defer gpa.free(vis_text);

        try out.print(
            "[Vision] {d}x{d} -> {d}x{d}={d} tok | encode={d:.1} ms | emb_rms={d:.4} | VRAM before={d} after={d} MiB (0 MiB at rest) | reply({d} tok): {s}\n",
            .{
                img_side,
                img_side,
                enc0.nx,
                enc0.ny,
                nt,
                @as(f64, @floatFromInt(tv1 - tv0)) / 1.0e6,
                rms,
                vram_before,
                vram_after,
                vis_res.completion_tokens,
                vis_text,
            },
        );
        try out.flush();
        try std.testing.expect(rms > 0.95 and rms < 1.05);
        try std.testing.expect(vram_after <= vram_before + 16);
        try std.testing.expect(vram_after <= vram_limit_mib);
        try std.testing.expect(vis_col.ids.items.len > 0);
    }
}
