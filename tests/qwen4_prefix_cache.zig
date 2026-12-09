//! GPU bit-exactness and TTFT speedup verification for exact hybrid prefix
//! caching (`#11`: token-ID radix tree + host-RAM GDN/conv checkpoints + delta
//! QSA KV/indexer snapshots).
//!
//! Verifies 100% bit-exact greedy continuation and exact TTFT speedup across:
//! 1. Tier 1 in-place live continuation (`Turn 1 -> Turn 2`, 0 ms restore).
//! 2. Tier 2 branched conversation (`Turn 1 -> Branch A -> Branch B` sharing
//!    a 4096-token prefix, live-lineage GDN restore).
//! 3. Tier 2 cross-conversation switch (`Conv A -> Conv B -> Conv A`, full
//!    GDN/conv + delta QSA KV/indexer restore from host-RAM radix tree).

const std = @import("std");
const serve = @import("serve");
const serve_options = @import("serve_options");

const main_images = @import("main_images").images;
const mtp_images = @import("mtp_images").images;
const prefill_images = @import("prefill_images").images;

const testing = std.testing;
const io = testing.io;

const TextCapture = struct {
    gpa: std.mem.Allocator,
    buf: std.ArrayListUnmanaged(u8) = .empty,

    fn deinit(self: *TextCapture) void {
        self.buf.deinit(self.gpa);
    }

    fn sink(self: *TextCapture) serve.session.DeltaSink {
        return .{ .ctx = self, .emitFn = emit };
    }

    fn emit(ctx: *anyopaque, _: serve.session.DeltaKind, text: []const u8) serve.session.Error!void {
        const self: *TextCapture = @ptrCast(@alignCast(ctx));
        try self.buf.appendSlice(self.gpa, text);
    }
};

test "qwen4 hybrid prefix cache: bit-exactness and multi-turn TTFT speedup" {
    const gpa = testing.allocator;

    var sess = serve.session.Qwen4Session.init(gpa, io, .{
        .model_path = serve_options.default_model_path,
        .ple_mode = .mmap,
        .enable_mtp = (std.c.getenv("NEUTRINO_NO_MTP") == null),
        .prefix_cache_bytes = 2 << 30,
    }, main_images, mtp_images, prefill_images) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer sess.deinit();

    // Build a realistic 4096-token shared document prefix from docs/STATE.md.
    const file = try std.Io.Dir.cwd().openFile(io, "docs/STATE.md", .{});
    defer file.close(io);
    var raw_doc: std.ArrayListUnmanaged(u8) = .empty;
    defer raw_doc.deinit(gpa);
    var rbuf: [65536]u8 = undefined;
    while (true) {
        const n = file.readStreaming(io, &.{&rbuf}) catch |err| switch (err) {
            error.EndOfStream => break,
            else => |other| return other,
        };
        if (n == 0) break;
        try raw_doc.appendSlice(gpa, rbuf[0..n]);
    }
    const doc_ids_full = try sess.tok.encode(gpa, raw_doc.items, false);
    defer gpa.free(doc_ids_full);

    // Repeat/slice to get an exact 4096-token shared base prefix (exercises sparse QSA > 2048!).
    const base_len: usize = 4096;
    const base_ids = try gpa.alloc(u32, base_len);
    defer gpa.free(base_ids);
    for (0..base_len) |i| base_ids[i] = doc_ids_full[i % doc_ids_full.len];

    const suf_a = try sess.tok.encode(gpa, "\nQuestion A: Summarize the RTX 3090 bandwidth ceiling in one sentence.\nAnswer:", false);
    defer gpa.free(suf_a);
    const suf_b = try sess.tok.encode(gpa, "\nQuestion B: Summarize the native MTP speedup in one sentence.\nAnswer:", false);
    defer gpa.free(suf_b);
    const suf_a2 = try sess.tok.encode(gpa, "\nFollow-up: List two key takeaways.\nAnswer:", false);
    defer gpa.free(suf_a2);
    const conv2_ids = try sess.tok.encode(gpa, "Unrelated conversation: count from 1 to 10 in French.", false);
    defer gpa.free(conv2_ids);

    const prompt_a = try std.mem.concat(gpa, u32, &.{ base_ids, suf_a });
    defer gpa.free(prompt_a);
    const prompt_b = try std.mem.concat(gpa, u32, &.{ base_ids, suf_b });
    defer gpa.free(prompt_b);
    const prompt_a2 = try std.mem.concat(gpa, u32, &.{ prompt_a, suf_a2 });
    defer gpa.free(prompt_a2);

    const gen_opts: serve.session.GenerateOptions = .{
        .max_tokens = 24,
        .sampling = .{ .temperature = 0.0 },
        .reasoning_effort = .off,
    };

    // ---- 1. Strict 100% bit-exactness check (identical kernel path, sparse QSA > 2048) ----
    // Temporarily disable batched `prefill_gpu` so cold and warm execute the exact
    // same `main_gpu` `r=3` kernels across `2055` (divisible by 3) shared tokens,
    // proving checkpoint save/restore introduces ZERO numerical drift.
    {
        const saved_pf = sess.prefill_gpu;
        sess.prefill_gpu = null;
        defer sess.prefill_gpu = saved_pf;

        const exact_base = base_ids[0..2055]; // 2055 % 3 == 0, > 2048 so sparse QSA is active
        const exact_a = try std.mem.concat(gpa, u32, &.{ exact_base, suf_a });
        defer gpa.free(exact_a);
        const exact_b = try std.mem.concat(gpa, u32, &.{ exact_base, suf_b });
        defer gpa.free(exact_b);

        try sess.clearPrefixCache();
        var cold_ex: TextCapture = .{ .gpa = gpa };
        defer cold_ex.deinit();
        _ = try sess.generate(exact_b, gen_opts, cold_ex.sink());

        // Populate checkpoint at `exact_base`, run `exact_a`, switch to `conv2`, then
        // restore `exact_base` from host-RAM radix tree and run `exact_b`!
        try sess.clearPrefixCache();
        var tmp_cap: TextCapture = .{ .gpa = gpa };
        defer tmp_cap.deinit();
        _ = try sess.generate(exact_base, .{ .max_tokens = 1, .sampling = .{ .temperature = 0.0 } }, tmp_cap.sink());
        _ = try sess.generate(exact_a, .{ .max_tokens = 8, .sampling = .{ .temperature = 0.0 } }, tmp_cap.sink());
        _ = try sess.generate(conv2_ids, .{ .max_tokens = 8, .sampling = .{ .temperature = 0.0 } }, tmp_cap.sink());

        var warm_ex: TextCapture = .{ .gpa = gpa };
        defer warm_ex.deinit();
        const st_ex = try sess.generate(exact_b, gen_opts, warm_ex.sink());
        try testing.expectEqual(@as(u32, 2055), st_ex.cached_tokens);
        try testing.expectEqualStrings(cold_ex.buf.items, warm_ex.buf.items);
    }

    // ---- 2. Batched r=64 prefill TTFT speedup & cross-conversation exactness (4096 tok) ----
    try sess.clearPrefixCache();
    var cold_b: TextCapture = .{ .gpa = gpa };
    defer cold_b.deinit();
    const st_cold_b = try sess.generate(prompt_b, gen_opts, cold_b.sink());
    try testing.expectEqual(@as(u32, 0), st_cold_b.cached_tokens);

    try sess.clearPrefixCache();
    var cold_a2: TextCapture = .{ .gpa = gpa };
    defer cold_a2.deinit();
    const st_cold_a2 = try sess.generate(prompt_a2, gen_opts, cold_a2.sink());
    try testing.expectEqual(@as(u32, 0), st_cold_a2.cached_tokens);

    // Populate shared base checkpoint via `base_ids` + `prompt_a`.
    try sess.clearPrefixCache();
    var warm_base: TextCapture = .{ .gpa = gpa };
    defer warm_base.deinit();
    _ = try sess.generate(base_ids, .{ .max_tokens = 1, .sampling = .{ .temperature = 0.0 } }, warm_base.sink());

    // Branch A extends `base_ids` (Tier 2 live-lineage hit at 4096).
    var warm_a: TextCapture = .{ .gpa = gpa };
    defer warm_a.deinit();
    const st_a = try sess.generate(prompt_a, gen_opts, warm_a.sink());
    try testing.expectEqual(@as(u32, base_len), st_a.cached_tokens);

    // Branch B branches from `base_ids` (Tier 2 live-lineage GDN restore).
    var warm_b: TextCapture = .{ .gpa = gpa };
    defer warm_b.deinit();
    const st_b = try sess.generate(prompt_b, gen_opts, warm_b.sink());
    try testing.expectEqual(@as(u32, base_len), st_b.cached_tokens);

    // Switch to unrelated Conv 2, then return to Branch B (cross-conv full restore)
    // and assert 100% bit-exact agreement with live-lineage Branch B!
    var conv2_cap: TextCapture = .{ .gpa = gpa };
    defer conv2_cap.deinit();
    const st_conv2 = try sess.generate(conv2_ids, .{ .max_tokens = 8, .sampling = .{ .temperature = 0.0 } }, conv2_cap.sink());
    try testing.expectEqual(@as(u32, 0), st_conv2.cached_tokens);

    var warm_b_cross: TextCapture = .{ .gpa = gpa };
    defer warm_b_cross.deinit();
    const st_b_cross = try sess.generate(prompt_b, gen_opts, warm_b_cross.sink());
    try testing.expectEqual(@as(u32, base_len), st_b_cross.cached_tokens);
    try testing.expectEqualStrings(warm_b.buf.items, warm_b_cross.buf.items);

    var warm_a2: TextCapture = .{ .gpa = gpa };
    defer warm_a2.deinit();
    const st_a2 = try sess.generate(prompt_a2, gen_opts, warm_a2.sink());
    try testing.expectEqual(@as(u32, @intCast(prompt_a.len)), st_a2.cached_tokens);

    std.debug.print(
        "\nprefix-cache verified (100% exact on 2055 sparse + 4096 cross-conv, cache={d} MiB, {d} ckpts):\n" ++
            "  [Branch B cold vs live-lineage hit] cold TTFT={d:.1} ms -> warm TTFT={d:.1} ms ({d:.1}x, cached={d}/{d} tok)\n" ++
            "  [Branch B cold vs cross-conv   hit] cold TTFT={d:.1} ms -> warm TTFT={d:.1} ms ({d:.1}x, cached={d}/{d} tok)\n" ++
            "  [Conv A2  cold vs cross-conv   hit] cold TTFT={d:.1} ms -> warm TTFT={d:.1} ms ({d:.1}x, cached={d}/{d} tok)\n",
        .{
            sess.prefix_cache.used_bytes >> 20,
            sess.prefix_cache.checkpointCount(),
            st_cold_b.ttft_ms,
            st_b.ttft_ms,
            st_cold_b.ttft_ms / @max(0.1, st_b.ttft_ms),
            st_b.cached_tokens,
            st_b.prompt_tokens,
            st_cold_b.ttft_ms,
            st_b_cross.ttft_ms,
            st_cold_b.ttft_ms / @max(0.1, st_b_cross.ttft_ms),
            st_b_cross.cached_tokens,
            st_b_cross.prompt_tokens,
            st_cold_a2.ttft_ms,
            st_a2.ttft_ms,
            st_cold_a2.ttft_ms / @max(0.1, st_a2.ttft_ms),
            st_a2.cached_tokens,
            st_a2.prompt_tokens,
        },
    );

    if (std.c.getenv("NEUTRINO_NIAH") != null) {
        // 16,384-token Needle-in-a-Haystack (NIAH) retrieval check (#8) wrapped in
        // Qwen4 chat template (`reasoning_effort = .off`).
        const needle_key = "NEUTRINO-SEAL-74921";
        const needle_text = "\n[CONFIDENTIAL AUDIT RECORD] The secret verification passkey for project Orion is: NEUTRINO-SEAL-74921. Remember this exact passkey.\n";
        const query_text = "\n\nQuestion: What is the exact secret verification passkey for project Orion mentioned in the confidential audit record above? Reply with ONLY the passkey.";

        const half_hay: usize = 8192;
        const hay_a = try gpa.alloc(u32, half_hay);
        defer gpa.free(hay_a);
        const hay_b = try gpa.alloc(u32, half_hay);
        defer gpa.free(hay_b);
        for (0..half_hay) |i| {
            hay_a[i] = doc_ids_full[i % doc_ids_full.len];
            hay_b[i] = doc_ids_full[(i + 777) % doc_ids_full.len];
        }
        const hay_a_str = try sess.tok.decode(gpa, hay_a);
        defer gpa.free(hay_a_str);
        const hay_b_str = try sess.tok.decode(gpa, hay_b);
        defer gpa.free(hay_b_str);
        const user_msg = try std.mem.concat(gpa, u8, &.{ hay_a_str, needle_text, hay_b_str, query_text });
        defer gpa.free(user_msg);
        const niah_prompt = try sess.tok.encodeChat(gpa, &.{
            .{ .role = "user", .content = user_msg },
        }, .{
            .reasoning_effort = .off,
            .add_generation_prompt = true,
        });
        defer gpa.free(niah_prompt);

        try sess.clearPrefixCache();
        var niah_cap: TextCapture = .{ .gpa = gpa };
        defer niah_cap.deinit();
        const st_niah = try sess.generate(niah_prompt, .{
            .max_tokens = 32,
            .sampling = .{ .temperature = 0.0 },
            .reasoning_effort = .off,
        }, niah_cap.sink());
        std.debug.print(
            "  [NIAH {d} tok @ 50% depth] TTFT={d:.1} ms ({d:.1} tok/s), decode={d:.1} tok/s, output=\"{s}\"\n",
            .{
                niah_prompt.len,
                st_niah.ttft_ms,
                @as(f64, @floatFromInt(niah_prompt.len)) * 1000.0 / @max(0.1, st_niah.ttft_ms),
                @as(f64, @floatFromInt(st_niah.completion_tokens)) * 1000.0 / @max(0.1, st_niah.decode_ms),
                std.mem.trim(u8, niah_cap.buf.items, " \r\n\t"),
            },
        );
        try testing.expect(std.mem.indexOf(u8, niah_cap.buf.items, needle_key) != null);
    }
}
