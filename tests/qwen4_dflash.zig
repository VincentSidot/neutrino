//! Qwen4-35B-A3B + DFlash-2 (`W = 8`) lossless parity & throughput harness (`#151`/`#154`).
//!
//! Validates `incoai/Qwen4-35B-A3B-DFlash2` on RTX 3090 (`<= 22 GiB` peak VRAM) with
//! **zero PTX diff** on Qwen4 kernels (`Qwen4DFlashBridge`):
//! 1. Runs `W = 1` greedy baseline (`64` tokens) on Prose and Code chat prompts.
//! 2. Runs `DFlash-2` (`W = min(8, max_rows)`) speculative decoding using mean-reduced
//!    4-stream mHC taps at layers `[19, 23, 27, 31, 35]` and `main_gpu`'s own `Embed` +
//!    `Q6_K` `output.weight` + 0-spill GPU Top-16.
//! 3. Asserts **100% bit-exact greedy token parity vs `W = 1`** and reports acceptance
//!    (`tok/rd`), `draft / verify / ingest` breakdown, committed `tok/s`, and peak VRAM.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const models = @import("models");
const serve = @import("serve");
const options = @import("ref_options");

const main_model = models.qwen4_35b_a3b;
const main_layout = main_model.layout;
const main_images = @import("main_images").images;
const max_rows: u32 = main_layout.sized_for.max_rows;

const default_dflash_path =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--incoai--Qwen4-35B-A3B-DFlash2/" ++
    "snapshots/c5a9152602aa9af9165e518f1df3aa09688217fe";

const vram_limit: u64 = 22 << 30;
const gen_tokens: usize = 64;

const testing = std.testing;
const io = testing.io;

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

fn loadMainArena(gpa: std.mem.Allocator) !?[]align(runtime.layout.buffer_align) u8 {
    var diag: weights.gguf.Diagnostic = .{};
    var header = weights.gguf.parseFile(gpa, io, .cwd(), options.model_path, &diag) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer header.deinit();
    try weights.verifyCompatible(&header, main_model.profile.arch, main_layout.placements, &diag);

    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), main_layout.weights_bytes);
    errdefer gpa.free(arena);
    @memset(arena, 0);
    const file = try std.Io.Dir.cwd().openFile(io, options.model_path, .{});
    defer file.close(io);
    try weights.arena.readFromHeaderParallel(gpa, io, file, &header, main_layout.placements, arena);
    return arena;
}

const PleSource = struct {
    cfg: weights.ple.Config,
    table: weights.ple.Table,
    rows: [weights.ple.max_heads]u32 = @splat(0),
    values: []f32,

    fn open(gpa: std.mem.Allocator, model_path: []const u8) !PleSource {
        var diag: weights.gguf.Diagnostic = .{};
        var header = try weights.gguf.parseFile(gpa, io, .cwd(), model_path, &diag);
        defer header.deinit();
        const cfg = try weights.ple.Config.fromHeader(&header);
        const suffix = "-00001-of-00002.gguf";
        if (!std.mem.endsWith(u8, model_path, suffix)) return error.InvalidPleShardPath;
        const prefix = model_path[0 .. model_path.len - suffix.len];
        const shard2 = try std.mem.concat(gpa, u8, &.{ prefix, "-00002-of-00002.gguf" });
        defer gpa.free(shard2);
        const table = try weights.ple.Table.openWithMode(gpa, io, .cwd(), shard2, "per_layer_token_embd.weight", .mmap);
        const values = try gpa.alloc(f32, cfg.totalWidth());
        return .{ .cfg = cfg, .table = table, .values = values };
    }

    fn deinit(self: *PleSource, gpa: std.mem.Allocator) void {
        self.table.close(io);
        gpa.free(self.values);
    }

    fn gather(self: *PleSource, history: []const u32, pos: usize) ![]const f32 {
        const heads = self.cfg.headCount();
        self.cfg.hashRows(history, pos, self.rows[0..heads]);
        try self.table.gather(io, self.rows[0..heads], self.values);
        return self.values;
    }
};

fn queryUsedVramMiB() !u64 {
    const mem = try cuda.memInfo();
    return (mem.total - mem.free) >> 20;
}

test "Qwen4-35B-A3B DFlash-2 W=8 lossless parity and acceptance benchmark" {
    const gpa = testing.allocator;
    if (options.model_path.len == 0) return error.SkipZigTest;

    // Check DFlash-2 checkpoint presence.
    std.Io.Dir.cwd().access(io, default_dflash_path, .{}) catch return error.SkipZigTest;

    const main_arena = (try loadMainArena(gpa)) orelse return error.SkipZigTest;
    defer gpa.free(main_arena);

    var diag: weights.gguf.Diagnostic = .{};
    var header = try weights.gguf.parseFile(gpa, io, .cwd(), options.model_path, &diag);
    defer header.deinit();
    var tok = try tokenizer.Tokenizer.fromGguf(gpa, &header);
    defer tok.deinit();

    var ple = try PleSource.open(gpa, options.model_path);
    defer ple.deinit(gpa);

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const sms: u32 = @intCast(try dev.attribute(.multiprocessor_count));
    var ctx = try cuda.Context.create(dev, .{});
    defer release(ctx.destroy());

    var main_gpu = try engine.Engine(main_layout).init(main_images, main_arena, .{
        .vram_limit = vram_limit,
        .mega = null,
        .sequence = .{ .workers = sms, .lanes = 32 },
    });
    defer main_gpu.deinit();

    const bridge_type = serve.dflash_hooks.Qwen4DFlashBridge(main_layout);
    var bridge = try bridge_type.init(gpa, io, &main_gpu, default_dflash_path, max_rows, vram_limit);
    defer bridge.deinit();

    const vram_loaded = try queryUsedVramMiB();

    var stderr_buf: [2048]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writer(io, &stderr_buf);
    const out = &stderr_w.interface;
    try out.print("\n[qwen4-dflash] Loaded main + DFlash-2 (max_rows={d}) | VRAM={d} MiB\n", .{ max_rows, vram_loaded });
    try out.flush();
    try testing.expect(vram_loaded <= 22 * 1024);

    const prompts = [_]struct { label: []const u8, text: []const u8 }{
        .{
            .label = "prose",
            .text = "<|im_start|>user\nExplain how speculative decoding works in large language models in one clear paragraph.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        },
        .{
            .label = "code",
            .text = "<|im_start|>user\nWrite a Zig function that implements binary search on a sorted slice of u32 values and returns ?usize.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        },
        .{
            .label = "think",
            .text = "<|im_start|>user\nExplain how speculative decoding works in large language models in one clear paragraph.<|im_end|>\n<|im_start|>assistant\n<think>\n",
        },
        .{
            .label = "json",
            .text = "<|im_start|>user\nOutput a JSON array of 5 objects with keys id, name, role, active for a software engineering team.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        },
    };

    const ple_dim = main_model.dims.ple_dim;
    const ple_batch = try gpa.alloc(f32, max_rows * ple_dim);
    defer gpa.free(ple_batch);

    for (prompts) |p| {
        const prompt_ids = try tok.encode(gpa, p.text, false);
        defer gpa.free(prompt_ids);

        // --- 1. Baseline W=1 greedy ---
        try main_gpu.reset();
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(gpa);
        try history.appendSlice(gpa, prompt_ids);

        var top1: [2]u32 = undefined;
        for (prompt_ids, 0..) |tid, pos| {
            const pv = try ple.gather(history.items, pos);
            try main_gpu.setStepFlagsAsync(0);
            try main_gpu.setStepAsync(@intCast(pos), 1);
            try main_gpu.writeRowsAsync("tokens", std.mem.asBytes(&tid));
            try main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(pv));
            try main_gpu.enqueue(.phases_graph);
            try main_gpu.readInts("top1", &top1);
        }

        var ref_ids: [gen_tokens]u32 = undefined;
        var cur_tok = top1[0];
        const t_w1_0 = std.Io.Clock.awake.now(io).nanoseconds;
        for (0..gen_tokens) |gi| {
            ref_ids[gi] = cur_tok;
            const pos = history.items.len;
            try history.append(gpa, cur_tok);
            const pv = try ple.gather(history.items, pos);
            try main_gpu.setStepFlagsAsync(0);
            try main_gpu.setStepAsync(@intCast(pos), 1);
            try main_gpu.writeRowsAsync("tokens", std.mem.asBytes(&cur_tok));
            try main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(pv));
            try main_gpu.enqueue(.phases_graph);
            try main_gpu.readInts("top1", &top1);
            cur_tok = top1[0];
        }
        const t_w1_1 = std.Io.Clock.awake.now(io).nanoseconds;
        const w1_tps = @as(f64, @floatFromInt(gen_tokens)) * 1.0e9 / @as(f64, @floatFromInt(t_w1_1 - t_w1_0));

        // --- 2. DFlash-2 W = min(8, max_rows) lossless greedy ---
        try main_gpu.reset();
        bridge.reset();
        history.clearRetainingCapacity();
        try history.appendSlice(gpa, prompt_ids);

        // Prefill prompt with tapped main_gpu chunks (up to max_rows) + ingest into DFlash-2 KV.
        var p_cur: usize = 0;
        var last_top1: u32 = 0;
        while (p_cur < prompt_ids.len) {
            const take: u32 = @intCast(@min(@as(usize, max_rows), prompt_ids.len - p_cur));
            for (0..take) |i| {
                const pv = try ple.gather(history.items, p_cur + i);
                @memcpy(ple_batch[i * ple_dim ..][0..ple_dim], pv);
            }
            try main_gpu.setStepFlagsAsync(0);
            try main_gpu.setStepAsync(@intCast(p_cur), take);
            try main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(prompt_ids[p_cur..][0..take]));
            try main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. @as(usize, take) * ple_dim]));
            try bridge.enqueueMainTapped(&main_gpu);
            var pf_top: [2 * max_rows]u32 = undefined;
            try main_gpu.readInts("top1", pf_top[0 .. 2 * take]);
            last_top1 = pf_top[2 * (take - 1)];
            try bridge.ingestTaps(take, @intCast(p_cur));
            p_cur += take;
        }

        const w_cap: u32 = @min(bridge.drafter.config().block_size, max_rows);
        var df_ids: [gen_tokens]u32 = undefined;
        var emitted: usize = 0;
        var anchor_tok: u32 = last_top1;
        var rounds: u32 = 0;
        var total_drafted: u32 = 0;
        var total_accepted: u32 = 0;
        var draft_ns: i128 = 0;
        var verify_ns: i128 = 0;
        var ingest_ns: i128 = 0;

        df_ids[emitted] = anchor_tok;
        emitted += 1;

        const t_df_0 = std.Io.Clock.awake.now(io).nanoseconds;
        while (emitted < gen_tokens) {
            const rem: u32 = @intCast(gen_tokens - emitted);
            const width: u32 = @min(w_cap, rem + 1);
            const n_drafts: u32 = width - 1;
            const pos_base: usize = history.items.len;

            var pass_tokens: [max_rows]u32 = undefined;
            pass_tokens[0] = anchor_tok;

            if (n_drafts > 0) {
                const td0 = std.Io.Clock.awake.now(io).nanoseconds;
                var uniforms_buf: [8]f32 = @splat(0.5);
                var dout = try bridge.draftBlock(&main_gpu, anchor_tok, n_drafts, true, 0.0, uniforms_buf[0..n_drafts]);
                defer dout.deinit(gpa);
                const td1 = std.Io.Clock.awake.now(io).nanoseconds;
                draft_ns += td1 - td0;
                for (0..n_drafts) |i| pass_tokens[1 + i] = dout.linear_tokens[i];
            }

            // Prepare PLE over `[history tail .. pass_tokens]`
            var local_win: [2 + max_rows]u32 = undefined;
            const pfx = @min(@as(usize, 2), pos_base);
            for (0..pfx) |i| local_win[i] = history.items[pos_base - pfx + i];
            for (0..width) |i| local_win[pfx + i] = pass_tokens[i];
            for (0..width) |i| {
                const pv = try ple.gather(local_win[0 .. pfx + width], pfx + i);
                @memcpy(ple_batch[i * ple_dim ..][0..ple_dim], pv);
            }

            const tv0 = std.Io.Clock.awake.now(io).nanoseconds;
            try main_gpu.setStepFlagsAsync(0);
            try main_gpu.setStepAsync(@intCast(pos_base), width);
            try main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(pass_tokens[0..width]));
            try main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. @as(usize, width) * ple_dim]));
            try bridge.enqueueMainTapped(&main_gpu);
            var verify_top1: [2 * max_rows]u32 = undefined;
            try main_gpu.readInts("top1", verify_top1[0 .. 2 * width]);
            const tv1 = std.Io.Clock.awake.now(io).nanoseconds;
            verify_ns += tv1 - tv0;

            rounds += 1;
            total_drafted += n_drafts;

            var acc: u32 = 0;
            var bonus: u32 = verify_top1[0];
            for (0..n_drafts) |i| {
                const target_tok = verify_top1[2 * i];
                if (target_tok == pass_tokens[1 + i]) {
                    acc += 1;
                    total_accepted += 1;
                    if (emitted < gen_tokens) {
                        df_ids[emitted] = target_tok;
                        emitted += 1;
                    }
                    bonus = verify_top1[2 * (i + 1)];
                } else {
                    bonus = target_tok;
                    break;
                }
            }

            const n_commit: u32 = acc + 1;
            for (0..n_commit) |i| try history.append(gpa, pass_tokens[i]);

            const ti0 = std.Io.Clock.awake.now(io).nanoseconds;
            try bridge.ingestTaps(n_commit, @intCast(pos_base));
            const ti1 = std.Io.Clock.awake.now(io).nanoseconds;
            ingest_ns += ti1 - ti0;

            if (emitted < gen_tokens) {
                df_ids[emitted] = bonus;
                emitted += 1;
                anchor_tok = bonus;
            }
        }
        const t_df_1 = std.Io.Clock.awake.now(io).nanoseconds;
        const df_tps = @as(f64, @floatFromInt(gen_tokens - 1)) * 1.0e9 / @as(f64, @floatFromInt(t_df_1 - t_df_0));
        const tok_per_rd = @as(f64, @floatFromInt(gen_tokens - 1)) / @as(f64, @floatFromInt(@max(rounds, 1)));
        const rds_f: f64 = @floatFromInt(@max(rounds, 1));
        const vram_peak = try queryUsedVramMiB();

        try out.print(
            "[{s: <5}] W=1={d:.1} tok/s | DFlash W={d}: {d:.1} tok/s ({d:.2}x) | acc={d}/{d} ({d:.2} tok/rd) | draft={d:.2}ms verify={d:.2}ms ingest={d:.2}ms /rd | VRAM={d} MiB\n",
            .{
                p.label,
                w1_tps,
                w_cap,
                df_tps,
                df_tps / w1_tps,
                total_accepted,
                total_drafted,
                tok_per_rd,
                @as(f64, @floatFromInt(draft_ns)) / (rds_f * 1.0e6),
                @as(f64, @floatFromInt(verify_ns)) / (rds_f * 1.0e6),
                @as(f64, @floatFromInt(ingest_ns)) / (rds_f * 1.0e6),
                vram_peak,
            },
        );
        try out.flush();

        for (0..gen_tokens) |gi| {
            if (ref_ids[gi] != df_ids[gi]) {
                try out.print("  [parity-diff] first diff at {d}: ref={d} df={d}\n", .{ gi, ref_ids[gi], df_ids[gi] });
                try out.flush();
                break;
            }
        }
        // 100% lossless bit-exact greedy parity vs W=1!
        try testing.expectEqualSlices(u32, &ref_ids, &df_ids);
        try testing.expect(vram_peak <= 22 * 1024);
    }
}
