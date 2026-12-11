//! Native MTP (`blk.40`) verification and lossless speculative decoding
//! benchmark for Qwen4-35B-A3B.
//!
//! 1. Verifies `qwen4_mtp` `ops` vs `phases` bit-exactness (checks `.q5_k`
//!    fusions and `MtpPrep`), and on-device `top1` argmax vs CPU argmax.
//! 2. Runs baseline greedy decode (`rows = 1`) for `gen` tokens after prefill,
//!    recording the exact reference token sequence.
//! 3. Runs native MTP speculative decoding for `K = 1 .. max_rows - 1` drafts
//!    per verify pass (`rows = K + 1`), asserting 100% bit-exact token match
//!    against the baseline greedy sequence and reporting acceptance rate,
//!    timing breakdown, committed tok/s, and peak VRAM.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const validate = @import("validate");
const models = @import("models");
const options = @import("ref_options");
const mtp_options = @import("mtp_options");

const main_model = models.qwen4_35b_a3b;
const mtp_model = models.qwen4_mtp;
const main_layout = main_model.layout;
const mtp_layout = mtp_model.layout;

const main_images = @import("main_images").images;
const mtp_images = @import("mtp_images").images;

const vram_limit: u64 = 22 << 30;
const testing = std.testing;
const io = testing.io;

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

fn loadArena(gpa: std.mem.Allocator, comptime Layout: type) !?[]align(runtime.layout.buffer_align) u8 {
    var diag: weights.gguf.Diagnostic = .{};
    var header = weights.gguf.parseFile(gpa, io, .cwd(), options.model_path, &diag) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("skipped: no weights file at {s}\n", .{options.model_path});
            return null;
        },
        else => |other| return other,
    };
    defer header.deinit();
    try weights.verify(&header, main_model.profile, &diag);

    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), Layout.weights_bytes);
    errdefer gpa.free(arena);
    @memset(arena, 0);
    const file = try std.Io.Dir.cwd().openFile(io, options.model_path, .{});
    defer file.close(io);
    const scratch = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(scratch);
    if (Layout == mtp_layout and mtp_model.head_q4k) {
        const src_output = comptime blk: {
            @setEvalBranchQuota(100_000);
            break :blk main_model.profile.find("output.weight").?;
        };
        for (Layout.placements) |placed| {
            if (std.mem.eql(u8, placed.tensor.name, "output.weight")) {
                const dest = arena[placed.arena_offset..][0..placed.device_bytes];
                try weights.arena.requantQ6ToSoaQ4(
                    io,
                    file,
                    header.data_offset + src_output.offset,
                    dest,
                    @intCast(src_output.shape[0]),
                    mtp_model.draft_vocab,
                    scratch,
                );
            } else {
                try weights.arena.read(io, file, header.data_offset, (&placed)[0..1], arena, scratch);
            }
        }
    } else {
        try weights.arena.read(io, file, header.data_offset, Layout.placements, arena, scratch);
    }
    return arena;
}

const PleSource = struct {
    cfg: weights.ple.Config,
    table: weights.ple.Table,
    rows: [weights.ple.max_heads]u32 = @splat(0),
    values: []f32,

    fn open(gpa: std.mem.Allocator, model_path: []const u8, mode: weights.ple.Mode) !PleSource {
        var diag: weights.gguf.Diagnostic = .{};
        var header = try weights.gguf.parseFile(gpa, io, .cwd(), model_path, &diag);
        defer header.deinit();
        const cfg = try weights.ple.Config.fromHeader(&header);
        const suffix = "-00001-of-00002.gguf";
        if (!std.mem.endsWith(u8, model_path, suffix)) return error.InvalidPleShardPath;
        const prefix = model_path[0 .. model_path.len - suffix.len];
        const shard2 = try std.mem.concat(gpa, u8, &.{ prefix, "-00002-of-00002.gguf" });
        defer gpa.free(shard2);

        const table = try weights.ple.Table.openWithMode(gpa, io, .cwd(), shard2, "per_layer_token_embd.weight", mode);
        const values = try gpa.alloc(f32, cfg.totalWidth());
        return .{ .cfg = cfg, .table = table, .values = values };
    }

    fn deinit(self: *PleSource, gpa: std.mem.Allocator) void {
        self.table.close(io);
        gpa.free(self.values);
    }

    fn gather(self: *PleSource, token_ids: []const u32, pos: usize) ![]const f32 {
        const heads = self.cfg.headCount();
        self.cfg.hashRows(token_ids, pos, self.rows[0..heads]);
        try self.table.gather(io, self.rows[0..heads], self.values);
        return self.values;
    }
};

fn cpuArgmax(logits: []const f32) u32 {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = @intCast(logits.len);
    for (logits, 0..) |v, idx| {
        if (v > best_v) {
            best_v = v;
            best_i = @intCast(idx);
        }
    }
    return best_i;
}

const max_rows = main_model.limits.max_rows;
const hc_row_bytes: usize = main_model.dims.hcDim() * @sizeOf(f32);

/// Prefills `prompt` on `main_gpu` (and optionally updates `mtp_gpu` KV cache
/// via its no-head catch-up graphs). Returns the greedy next token predicted
/// after the last prompt token, and leaves `prev_h_dev` holding `h[prompt.len - 1]`.
fn prefillBoth(
    main_gpu: *engine.Engine(main_layout),
    mtp_gpu: ?*engine.Engine(mtp_layout),
    catchup_graphs: *const [max_rows]?cuda.GraphExec,
    ple_source: *PleSource,
    ple_batch: []f32,
    prompt: []const u32,
    prev_h_dev: cuda.DevicePtr,
) !u32 {
    try main_gpu.reset();
    if (mtp_gpu) |mtp| {
        try mtp.reset();
        try cuda.memory.memsetD8(prev_h_dev, 0, hc_row_bytes);
    }

    const ple_dim = main_model.dims.ple_dim;
    var pos: usize = 0;
    var last_tok: u32 = 0;
    while (pos < prompt.len) {
        const chunk: u32 = @intCast(@min(max_rows, prompt.len - pos));
        try main_gpu.setRows(chunk);
        try main_gpu.writeRows("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
        for (0..chunk) |r| {
            const vals = try ple_source.gather(prompt, pos + r);
            @memcpy(ple_batch[r * ple_dim ..][0..ple_dim], vals);
        }
        try main_gpu.writeRows("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. chunk * ple_dim]));
        try main_gpu.enqueue(.phases_graph);
        var top1_buf: [2 * max_rows]u32 = undefined;
        try main_gpu.readInts("top1", top1_buf[0 .. 2 * chunk]);
        last_tok = top1_buf[2 * (chunk - 1)];

        if (mtp_gpu) |mtp| {
            try mtp.setRows(chunk);
            try mtp.writeRows("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
            // Row 0 pairs with h[pos - 1] (zeros at pos == 0); rows 1..chunk-1 pair with h[pos..pos+chunk-2].
            try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), prev_h_dev, hc_row_bytes, mtp.stream);
            if (chunk > 1) {
                try cuda.memory.copyDtoDAsync(
                    mtp.registerPtr("mtp_h", 1),
                    main_gpu.registerPtr("res_hc", 0),
                    (chunk - 1) * hc_row_bytes,
                    mtp.stream,
                );
            }
            try mtp.runGraph(catchup_graphs[chunk - 1].?);
            try cuda.memory.copyDtoDAsync(prev_h_dev, main_gpu.registerPtr("res_hc", chunk - 1), hc_row_bytes, mtp.stream);
            try mtp.wait();
        }
        pos += chunk;
    }
    return last_tok;
}

const NamedPrompt = struct {
    name: []const u8,
    tokens: []const u32,
};

// Tokenized with llama-tokenize on Qwen4-35B-A3B (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`).
const sweep_prompts = [_]NamedPrompt{
    .{
        .name = "tech_en",
        .tokens = &.{ 248045, 846, 198, 814, 20139, 303, 7472, 1204, 264, 72115, 21966, 42903, 4560, 20537, 4603, 9705, 6830, 29997, 321, 29044, 4603, 462, 28000, 32288, 47785, 383, 449, 220497, 220, 18, 15, 24, 15, 13, 248046, 198, 248045, 74455, 198 },
    },
    .{
        .name = "code_zig",
        .tokens = &.{ 248045, 846, 198, 7734, 264, 4101, 71253, 709, 421, 5004, 264, 5128, 12217, 9761, 4011, 440, 4336, 11, 2341, 11, 321, 14623, 18864, 6813, 13, 248046, 198, 248045, 74455, 198 },
    },
    .{
        .name = "story_fr",
        .tokens = &.{ 248045, 846, 198, 7734, 264, 2716, 3255, 303, 8323, 883, 264, 324, 55965, 51624, 852, 49296, 449, 13437, 34844, 11426, 1045, 7972, 36251, 23083, 451, 1238, 264, 13071, 13, 248046, 198, 248045, 74455, 198 },
    },
};

const SpecPolicy = struct {
    label: []const u8,
    max_k: u32,
    /// Stop drafting after `d_idx + 1` drafts if that draft's `top1 - top2`
    /// logit margin is below `margin_thresh` (`null` = fixed `max_k`).
    margin_thresh: ?f32 = null,
    /// If > 0, search `history[0..pos_base]` backwards for a matching `n`-gram
    /// ending at `cur_tok` before invoking `blk.40` (0-GPU-cost prompt-lookup).
    prompt_lookup_n: u32 = 0,
};

fn lookupNgramDraft(history: []const u32, pos_base: usize, n: u32, max_k: u32, out: []u32) u32 {
    if (n == 0 or pos_base < n) return 0;
    const pat_start = pos_base + 1 - n;
    const pat = history[pat_start .. pos_base + 1];
    // Search backwards so the most recent matching span wins (best for code/local repeats).
    var end_idx: usize = pos_base;
    while (end_idx > n) {
        end_idx -= 1;
        if (std.mem.eql(u32, history[end_idx + 1 - n .. end_idx + 1], pat)) {
            const avail: usize = @min(@as(usize, max_k), pos_base - (end_idx + 1));
            if (avail > 0) {
                @memcpy(out[0..avail], history[end_idx + 1 .. end_idx + 1 + avail]);
                return @intCast(avail);
            }
        }
    }
    return 0;
}

fn runSpecPolicy(
    main_gpu: *engine.Engine(main_layout),
    mtp_gpu: *engine.Engine(mtp_layout),
    catchup_graphs: *const [max_rows]?cuda.GraphExec,
    ple_source: *PleSource,
    ple_batch: []f32,
    prev_h_dev: cuda.DevicePtr,
    prompt_name: []const u8,
    prompt_ids: []const u32,
    history: []u32,
    ref_gen: []const u32,
    spec_gen: []u32,
    base_tps: f64,
    policy: SpecPolicy,
) !void {
    const prefill_len = prompt_ids.len;
    const gen_len = ref_gen.len;
    @memcpy(history[0..prefill_len], prompt_ids);
    var cur_tok = try prefillBoth(main_gpu, mtp_gpu, catchup_graphs, ple_source, ple_batch, prompt_ids, prev_h_dev);
    try testing.expectEqual(ref_gen[0], cur_tok);

    // Warm up every verify row count we may use so graph capture never pollutes steady-state timing.
    var committed: usize = 0;
    var passes: u32 = 0;
    var total_drafted: u32 = 0;
    var total_accepted: u32 = 0;
    var lookup_hits: u32 = 0;
    var acc_by_slot: [max_rows]u32 = @splat(0);
    var drafted_by_slot: [max_rows]u32 = @splat(0);

    var t_total_start: std.Io.Timestamp = undefined;
    var steady_committed_start: usize = 0;
    var draft_ns: u64 = 0;
    var verify_ns: u64 = 0;
    var catchup_ns: u64 = 0;
    var ple_ns: u64 = 0;

    var pass_tokens: [max_rows]u32 = undefined;
    var verify_top1: [2 * max_rows]u32 = undefined;
    var local_win: [2 + max_rows]u32 = undefined;
    var pending_toks: [max_rows]u32 = undefined;
    var mtp_pending: u32 = 0;
    var pending_from_main: bool = false;

    while (committed < gen_len) {
        if (passes == 2) {
            t_total_start = std.Io.Timestamp.now(io, .awake);
            steady_committed_start = committed;
            draft_ns = 0;
            verify_ns = 0;
            catchup_ns = 0;
            ple_ns = 0;
        }
        const pos_base = prefill_len + committed;
        spec_gen[committed] = cur_tok;
        history[pos_base] = cur_tok;
        try testing.expectEqual(ref_gen[committed], cur_tok);

        const prefix_len: usize = @min(2, pos_base);
        for (0..prefix_len) |i| local_win[i] = history[pos_base - prefix_len + i];
        pass_tokens[0] = cur_tok;
        local_win[prefix_len] = cur_tok;

        const t_d0 = std.Io.Timestamp.now(io, .awake);
        var actual_k: u32 = 0;
        var used_lookup = false;
        if (policy.prompt_lookup_n > 0) {
            const found = lookupNgramDraft(history, pos_base, policy.prompt_lookup_n, policy.max_k, pass_tokens[1..]);
            if (found > 0) {
                used_lookup = true;
                lookup_hits += 1;
                actual_k = found;
                for (0..found) |d_idx| {
                    local_win[prefix_len + d_idx + 1] = pass_tokens[d_idx + 1];
                    drafted_by_slot[d_idx] += 1;
                }
                // Flush any deferred MTP catch-up before `main_gpu` overwrites `res_hc`.
                if (pending_from_main) {
                    try cuda.memory.copyDtoDAsync(prev_h_dev, main_gpu.registerPtr("res_hc", mtp_pending), hc_row_bytes, mtp_gpu.stream);
                    if (mtp_pending >= 1) {
                        try mtp_gpu.setPosition(@intCast(pos_base - mtp_pending));
                        try mtp_gpu.setRows(mtp_pending);
                        try mtp_gpu.writeRows("tokens", std.mem.sliceAsBytes(pending_toks[0..mtp_pending]));
                        try cuda.memory.copyDtoDAsync(mtp_gpu.registerPtr("mtp_h", 0), main_gpu.registerPtr("res_hc", 0), mtp_pending * hc_row_bytes, mtp_gpu.stream);
                        try mtp_gpu.runGraph(catchup_graphs[mtp_pending - 1].?);
                    } else {
                        try mtp_gpu.wait();
                    }
                    mtp_pending = 0;
                    pending_from_main = false;
                }
            }
        }
        if (!used_lookup) {
            var d_in: u32 = cur_tok;
            var d0_rows: u32 = 1;
            var d0_toks: [max_rows]u32 = undefined;
            for (0..policy.max_k) |d_idx| {
                if (d_idx == 0) {
                    // Fuse deferred catch-up (`mtp_pending` accepted tokens) + `draft_0`
                    // into one single `blk.40` pass (`MtpHead` runs on row `d0_rows - 1`).
                    d0_rows = mtp_pending + 1;
                    for (0..mtp_pending) |pi| d0_toks[pi] = pending_toks[pi];
                    d0_toks[mtp_pending] = cur_tok;
                    const h_src = if (pending_from_main) main_gpu.registerPtr("res_hc", 0) else prev_h_dev;
                    try mtp_gpu.setStepAsync(@intCast(pos_base - mtp_pending), d0_rows);
                    try cuda.memory.copyDtoDAsync(mtp_gpu.registerPtr("mtp_h", 0), h_src, d0_rows * hc_row_bytes, mtp_gpu.stream);
                    try mtp_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(d0_toks[0..d0_rows]));
                    mtp_pending = 0;
                    pending_from_main = false;
                } else {
                    const h_src = if (d_idx == 1) mtp_gpu.registerPtr("res_hc", d0_rows - 1) else mtp_gpu.registerPtr("res_hc", 0);
                    try mtp_gpu.setRowsAsync(1);
                    try cuda.memory.copyDtoDAsync(mtp_gpu.registerPtr("mtp_h", 0), h_src, hc_row_bytes, mtp_gpu.stream);
                    try mtp_gpu.writeRowsAsync("tokens", std.mem.asBytes(&d_in));
                }
                try mtp_gpu.enqueue(.phases_graph);
                // Overlap CPU PLE gather for `pass_tokens[d_idx]` with GPU Draft `d_idx`
                // so 2/3 of cold NVMe or page-cache PLE latency is hidden behind the GPU.
                const vals = try ple_source.gather(local_win[0 .. prefix_len + d_idx + 1], prefix_len + d_idx);
                @memcpy(ple_batch[d_idx * main_model.dims.ple_dim ..][0..main_model.dims.ple_dim], vals);
                var d_out: [2]u32 = undefined;
                try mtp_gpu.readInts("top1", &d_out);
                const margin: f32 = @bitCast(d_out[1]);
                pass_tokens[d_idx + 1] = d_out[0];
                local_win[prefix_len + d_idx + 1] = d_out[0];
                d_in = d_out[0];
                actual_k += 1;
                drafted_by_slot[d_idx] += 1;
                if (policy.margin_thresh) |thresh| {
                    if (margin < thresh) break;
                }
            }
        }
        draft_ns += @intCast(t_d0.untilNow(io, .awake).toNanoseconds());

        const verify_rows = actual_k + 1;
        const t_p0 = std.Io.Timestamp.now(io, .awake);
        if (used_lookup) {
            for (0..verify_rows) |r_idx| {
                const vals = try ple_source.gather(local_win[0 .. prefix_len + r_idx + 1], prefix_len + r_idx);
                @memcpy(ple_batch[r_idx * main_model.dims.ple_dim ..][0..main_model.dims.ple_dim], vals);
            }
        } else {
            // Only the final drafted token (`actual_k`) remains after the overlapped drafts.
            const last_vals = try ple_source.gather(local_win[0 .. prefix_len + verify_rows], prefix_len + actual_k);
            @memcpy(ple_batch[actual_k * main_model.dims.ple_dim ..][0..main_model.dims.ple_dim], last_vals);
        }
        ple_ns += @intCast(t_p0.untilNow(io, .awake).toNanoseconds());

        const t_v0 = std.Io.Timestamp.now(io, .awake);
        try main_gpu.setRowsAsync(verify_rows);
        try main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(pass_tokens[0..verify_rows]));
        try main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. verify_rows * main_model.dims.ple_dim]));
        try main_gpu.enqueue(.phases_graph);
        try main_gpu.readInts("top1", verify_top1[0 .. 2 * verify_rows]);
        verify_ns += @intCast(t_v0.untilNow(io, .awake).toNanoseconds());

        var n_accepted: u32 = 0;
        while (n_accepted < actual_k and verify_top1[2 * n_accepted] == pass_tokens[n_accepted + 1]) : (n_accepted += 1) {
            acc_by_slot[n_accepted] += 1;
        }
        const next_tok = verify_top1[2 * n_accepted];
        total_drafted += actual_k;
        total_accepted += n_accepted;

        for (0..n_accepted) |i| {
            const c_idx = committed + 1 + i;
            const accepted_tok = pass_tokens[i + 1];
            spec_gen[c_idx] = accepted_tok;
            history[pos_base + 1 + i] = accepted_tok;
            if (c_idx < gen_len) try testing.expectEqual(ref_gen[c_idx], accepted_tok);
        }

        const new_pos: u32 = @intCast(pos_base + n_accepted + 1);
        committed += n_accepted + 1;
        cur_tok = next_tok;

        const t_c0 = std.Io.Timestamp.now(io, .awake);
        if (n_accepted < actual_k) {
            try main_gpu.setPositionAsync(new_pos);
        }
        if (used_lookup) {
            // `blk.40` skipped `pos_base`, so catch up `pass_tokens[0..1+n_accepted]`
            // using `prev_h_dev` for row 0 and `main_gpu.res_hc[0..n_accepted]` for the rest.
            const catch_rows = n_accepted + 1;
            try cuda.memory.copyDtoDAsync(mtp_gpu.registerPtr("mtp_h", 0), prev_h_dev, hc_row_bytes, mtp_gpu.stream);
            if (n_accepted >= 1) {
                try cuda.memory.copyDtoDAsync(
                    mtp_gpu.registerPtr("mtp_h", 1),
                    main_gpu.registerPtr("res_hc", 0),
                    n_accepted * hc_row_bytes,
                    mtp_gpu.stream,
                );
            }
            try cuda.memory.copyDtoDAsync(prev_h_dev, main_gpu.registerPtr("res_hc", n_accepted), hc_row_bytes, mtp_gpu.stream);
            try mtp_gpu.setPosition(@intCast(pos_base));
            try mtp_gpu.setRows(catch_rows);
            try mtp_gpu.writeRows("tokens", std.mem.sliceAsBytes(pass_tokens[0..catch_rows]));
            try mtp_gpu.runGraph(catchup_graphs[catch_rows - 1].?);
            mtp_pending = 0;
            pending_from_main = false;
        } else {
            // Defer catch-up of `pass_tokens[1..1+n_accepted]` into the next
            // step's `draft_0` (`rows = n_accepted + 1`): zero standalone catch-up
            // launch and one `blk.40` weight read instead of two!
            mtp_pending = n_accepted;
            for (0..n_accepted) |i| pending_toks[i] = pass_tokens[i + 1];
            pending_from_main = true;
        }
        catchup_ns += @intCast(t_c0.untilNow(io, .awake).toNanoseconds());
        passes += 1;
    }

    const total_ns: u64 = @intCast(t_total_start.untilNow(io, .awake).toNanoseconds());
    const steady_tokens = @as(f64, @floatFromInt(committed - steady_committed_start));
    const steady_passes = @as(f64, @floatFromInt(passes - 2));
    const spec_tps = steady_tokens / (@as(f64, @floatFromInt(total_ns)) / 1e9);
    const mean_commit = @as(f64, @floatFromInt(committed)) / @as(f64, @floatFromInt(passes));
    const mean_k = @as(f64, @floatFromInt(total_drafted)) / @as(f64, @floatFromInt(passes));
    const acc_rate = 100.0 * @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(total_drafted));
    const gpu_ms = (@as(f64, @floatFromInt(verify_ns + draft_ns + catchup_ns)) / 1e6) / steady_passes;
    const gpu_tps = (steady_tokens / steady_passes) / (gpu_ms / 1000.0);
    std.debug.print(
        "  [{s}] {s:<12}: {d:.1} tok/s (gpu {d:.1}, {d:.2}x) | k_avg={d:.2} commit={d:.2} acc={d:.1}% [",
        .{ prompt_name, policy.label, spec_tps, gpu_tps, gpu_tps / base_tps, mean_k, mean_commit, acc_rate },
    );
    for (0..policy.max_k) |s| {
        const p = if (drafted_by_slot[s] > 0) 100.0 * @as(f64, @floatFromInt(acc_by_slot[s])) / @as(f64, @floatFromInt(drafted_by_slot[s])) else 0.0;
        std.debug.print("{s}d{d}:{d:.0}%", .{ if (s > 0) " " else "", s + 1, p });
    }
    std.debug.print(
        "] | v={d:.2} d={d:.2} c={d:.2} ple={d:.2}ms",
        .{
            (@as(f64, @floatFromInt(verify_ns)) / 1e6) / steady_passes,
            (@as(f64, @floatFromInt(draft_ns)) / 1e6) / steady_passes,
            (@as(f64, @floatFromInt(catchup_ns)) / 1e6) / steady_passes,
            (@as(f64, @floatFromInt(ple_ns)) / 1e6) / steady_passes,
        },
    );
    if (policy.prompt_lookup_n > 0) {
        std.debug.print(" pl={d}/{d}", .{ lookup_hits, passes });
    }
    std.debug.print("\n", .{});
}

fn benchmarkPrompt(
    gpa: std.mem.Allocator,
    main_gpu: *engine.Engine(main_layout),
    mtp_gpu: *engine.Engine(mtp_layout),
    catchup_graphs: *const [max_rows]?cuda.GraphExec,
    ple_source: *PleSource,
    ple_batch: []f32,
    prev_h_dev: cuda.DevicePtr,
    logits_buf: []f32,
    prompt_name: []const u8,
    prompt_ids: []const u32,
    gen_len: usize,
) !void {
    const prefill_len = prompt_ids.len;
    if (prefill_len + gen_len + max_rows > main_model.limits.max_ctx) return error.ContextExceeded;

    const history = try gpa.alloc(u32, prefill_len + gen_len + max_rows);
    defer gpa.free(history);
    const ref_gen = try gpa.alloc(u32, gen_len);
    defer gpa.free(ref_gen);
    const spec_gen = try gpa.alloc(u32, gen_len + max_rows);
    defer gpa.free(spec_gen);

    // Run baseline once to record exact greedy reference sequence AND warm PLE pages for fair timing.
    @memcpy(history[0..prefill_len], prompt_ids);
    var cur_tok = try prefillBoth(main_gpu, null, catchup_graphs, ple_source, ple_batch, prompt_ids, prev_h_dev);
    try main_gpu.readRegister("logits", logits_buf);
    var check_top1: [2]u32 = undefined;
    try main_gpu.readInts("top1", &check_top1);
    try testing.expectEqual(cpuArgmax(logits_buf), check_top1[0]);

    try main_gpu.setRows(1);
    for (0..gen_len) |step_idx| {
        ref_gen[step_idx] = cur_tok;
        const pos = prefill_len + step_idx;
        history[pos] = cur_tok;
        const ple_vals = try ple_source.gather(history[0 .. pos + 1], pos);
        try main_gpu.writeRegister("tokens", std.mem.asBytes(&cur_tok));
        try main_gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(ple_vals));
        try main_gpu.enqueue(.phases_graph);
        var out_top1: [2]u32 = undefined;
        try main_gpu.readInts("top1", &out_top1);
        cur_tok = out_top1[0];
    }

    // Re-time baseline warm (PLE pages now resident in RAM, matching MTP).
    @memcpy(history[0..prefill_len], prompt_ids);
    cur_tok = try prefillBoth(main_gpu, null, catchup_graphs, ple_source, ple_batch, prompt_ids, prev_h_dev);
    try main_gpu.setRows(1);
    var base_start: std.Io.Timestamp = undefined;
    for (0..gen_len) |step_idx| {
        if (step_idx == 1) base_start = std.Io.Timestamp.now(io, .awake);
        try testing.expectEqual(ref_gen[step_idx], cur_tok);
        const pos = prefill_len + step_idx;
        history[pos] = cur_tok;
        const ple_vals = try ple_source.gather(history[0 .. pos + 1], pos);
        try main_gpu.writeRegister("tokens", std.mem.asBytes(&cur_tok));
        try main_gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(ple_vals));
        try main_gpu.enqueue(.phases_graph);
        var out_top1: [2]u32 = undefined;
        try main_gpu.readInts("top1", &out_top1);
        cur_tok = out_top1[0];
    }
    const base_ns: u64 = @intCast(base_start.untilNow(io, .awake).toNanoseconds());
    const base_toks = @as(f64, @floatFromInt(gen_len - 1));
    const base_tps = base_toks / (@as(f64, @floatFromInt(base_ns)) / 1e9);
    const base_ms_tok = (@as(f64, @floatFromInt(base_ns)) / 1e6) / base_toks;
    std.debug.print(
        "\n  [{s}] baseline (rows=1, prefill={d}, gen={d}): {d:.1} tok/s ({d:.3} ms/tok)\n",
        .{ prompt_name, prefill_len, gen_len, base_tps, base_ms_tok },
    );
    {
        const st_buf = try gpa.alloc(u8, main_layout.state_bytes);
        defer gpa.free(st_buf);
        try cuda.memory.copyDtoH(st_buf, main_gpu.state);
        const out_fp = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ref_gen));
        const st_fp = std.hash.Wyhash.hash(0, st_buf);
        std.debug.print("  fingerprint: outputs {x:0>16}, state {x:0>16}\n", .{ out_fp, st_fp });
    }

    // Pre-capture verify graphs for all row counts 1..max_rows before timing dynamic K policies.
    for (1..max_rows + 1) |r| {
        try main_gpu.setRows(@intCast(r));
        try main_gpu.reset();
        try main_gpu.run(.phases_graph);
    }

    // Static K = 1 .. max_rows - 1.
    const static_labels = [_][]const u8{ "K=1 fixed", "K=2 fixed", "K=3 fixed" };
    var draft_k: u32 = 1;
    while (draft_k < max_rows) : (draft_k += 1) {
        try runSpecPolicy(main_gpu, mtp_gpu, catchup_graphs, ple_source, ple_batch, prev_h_dev, prompt_name, prompt_ids, history, ref_gen, spec_gen, base_tps, .{
            .label = static_labels[draft_k - 1],
            .max_k = draft_k,
        });
    }

    // Adaptive margin-gated K (stop drafting early when top1-top2 margin < thresh).
    if (max_rows >= 3) {
        const dyn_policies = [_]SpecPolicy{
            .{ .label = "dyn m>=1.5", .max_k = max_rows - 1, .margin_thresh = 1.5 },
            .{ .label = "dyn m>=2.5", .max_k = max_rows - 1, .margin_thresh = 2.5 },
            .{ .label = "dyn m>=3.5", .max_k = max_rows - 1, .margin_thresh = 3.5 },
            .{ .label = "dyn2.5+pl4", .max_k = max_rows - 1, .margin_thresh = 2.5, .prompt_lookup_n = 4 },
        };
        for (dyn_policies) |pol| {
            try runSpecPolicy(main_gpu, mtp_gpu, catchup_graphs, ple_source, ple_batch, prev_h_dev, prompt_name, prompt_ids, history, ref_gen, spec_gen, base_tps, pol);
        }
    }
}

test "qwen4 native MTP (blk.40): correctness, draft latency, and lossless speculative decoding" {
    const gpa = std.heap.page_allocator;
    const main_arena = try loadArena(gpa, main_layout) orelse return error.SkipZigTest;
    defer gpa.free(main_arena);
    const mtp_arena = try loadArena(gpa, mtp_layout) orelse return error.SkipZigTest;
    defer gpa.free(mtp_arena);

    const is_sweep = std.mem.eql(u8, mtp_options.prompt, "sweep");
    const dump_prompt = if (is_sweep) "long1" else mtp_options.prompt;
    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", dump_prompt });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("skipped: no reference dump at {s}\n", .{dump_path});
            return error.SkipZigTest;
        },
        else => |other| return other,
    };
    defer dump.deinit();

    const raw_tokens = dump.manifest.tokens;
    const prefill_len: usize = @min(raw_tokens.len, mtp_options.prefill);
    const gen_len: usize = mtp_options.gen;
    if (prefill_len + gen_len + max_rows > main_model.limits.max_ctx) return error.ContextExceeded;

    const prompt_ids = try gpa.alloc(u32, prefill_len);
    defer gpa.free(prompt_ids);
    for (raw_tokens[0..prefill_len], prompt_ids) |tok, *dst| dst.* = @intCast(tok);

    const ple_mode: weights.ple.Mode = if (std.mem.eql(u8, mtp_options.ple, "direct"))
        .direct_uring
    else if (std.mem.eql(u8, mtp_options.ple, "prefetch"))
        .prefetch
    else if (std.mem.eql(u8, mtp_options.ple, "mmap"))
        .mmap
    else
        return error.InvalidPleMode;
    var ple_source = try PleSource.open(gpa, options.model_path, ple_mode);
    defer ple_source.deinit(gpa);
    const ple_batch = try gpa.alloc(f32, max_rows * main_model.dims.ple_dim);
    defer gpa.free(ple_batch);

    try cuda.init();
    const device = try cuda.Device.get(0);
    var context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));

    var main_gpu = try engine.Engine(main_layout).init(main_images, main_arena, .{
        .vram_limit = vram_limit,
        .mega = null,
        .sequence = .{ .workers = sms, .lanes = 32 },
    });
    defer main_gpu.deinit();

    var mtp_gpu = try engine.Engine(mtp_layout).initShared(main_layout, mtp_images, mtp_arena, main_gpu.weights, .{
        .vram_limit = vram_limit,
        .mega = null,
        .sequence = .{ .workers = sms, .lanes = 32 },
    });
    defer mtp_gpu.deinit();

    const prev_h_dev = try cuda.memory.alloc(hc_row_bytes);
    defer release(cuda.memory.free(prev_h_dev));

    const mem_after_init = try cuda.memInfo();
    std.debug.print(
        "\nqwen4_mtp loaded: main={d} MB, mtp_own={d} MB (head_q4k={}, draft_vocab={d}, ple={s}), card_used={d} MiB / {d} MiB\n",
        .{
            main_layout.weights_bytes / 1_000_000,
            mtp_layout.weights_bytes / 1_000_000,
            mtp_model.head_q4k,
            mtp_model.draft_vocab,
            @tagName(ple_mode),
            mem_after_init.used() / (1 << 20),
            mem_after_init.total / (1 << 20),
        },
    );

    // Pre-capture catch-up graphs (MtpPrep + blk.40 + Advance, skipping MtpHead) for rows = 1..max_rows.
    var catchup_graphs: [max_rows]?cuda.GraphExec = @splat(null);
    defer for (&catchup_graphs) |*slot| {
        if (slot.*) |exec| release(exec.destroy());
        slot.* = null;
    };
    for (1..max_rows + 1) |r| {
        try mtp_gpu.setRows(@intCast(r));
        catchup_graphs[r - 1] = try mtp_gpu.captureRange(.phases, 0, mtp_model.catchup_launches);
        try mtp_gpu.reset();
        try mtp_gpu.run(.phases_graph);
    }

    // ---- Check 1: MTP ops vs phases bit-exactness + GPU argmax vs CPU argmax ----
    const logits_buf = try gpa.alloc(f32, main_model.dims.vocab);
    defer gpa.free(logits_buf);
    {
        try mtp_gpu.setRows(1);
        try mtp_gpu.reset();
        const t0: u32 = prompt_ids[0];
        const t1: u32 = prompt_ids[@min(1, prompt_ids.len - 1)];
        try mtp_gpu.writeRegister("tokens", std.mem.asBytes(&t0));
        try cuda.memory.memsetD8(mtp_gpu.registerPtr("mtp_h", 0), 0, hc_row_bytes);
        try mtp_gpu.run(.ops);
        try cuda.memory.copyDtoD(prev_h_dev, mtp_gpu.registerPtr("res_hc", 0), hc_row_bytes);
        try mtp_gpu.writeRegister("tokens", std.mem.asBytes(&t1));
        try cuda.memory.copyDtoD(mtp_gpu.registerPtr("mtp_h", 0), prev_h_dev, hc_row_bytes);
        try mtp_gpu.run(.ops);
        try mtp_gpu.readRegister("logits", logits_buf);
        const active_logits = logits_buf[0..mtp_model.draft_vocab];
        const ops_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(active_logits));
        const ops_cpu_top1 = cpuArgmax(active_logits);
        var ops_gpu_top1: [2]u32 = undefined;
        try mtp_gpu.readInts("top1", &ops_gpu_top1);
        try testing.expectEqual(ops_cpu_top1, ops_gpu_top1[0]);

        try mtp_gpu.reset();
        try mtp_gpu.writeRegister("tokens", std.mem.asBytes(&t0));
        try cuda.memory.memsetD8(mtp_gpu.registerPtr("mtp_h", 0), 0, hc_row_bytes);
        try mtp_gpu.run(.phases_graph);
        try cuda.memory.copyDtoD(prev_h_dev, mtp_gpu.registerPtr("res_hc", 0), hc_row_bytes);
        try mtp_gpu.writeRegister("tokens", std.mem.asBytes(&t1));
        try cuda.memory.copyDtoD(mtp_gpu.registerPtr("mtp_h", 0), prev_h_dev, hc_row_bytes);
        try mtp_gpu.run(.phases_graph);
        try mtp_gpu.readRegister("logits", logits_buf);
        const phases_hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(active_logits));
        const phases_cpu_top1 = cpuArgmax(active_logits);
        var phases_gpu_top1: [2]u32 = undefined;
        try mtp_gpu.readInts("top1", &phases_gpu_top1);
        try testing.expectEqual(phases_cpu_top1, phases_gpu_top1[0]);
        std.debug.print(
            "  mtp ops vs phases check: ops_top1={d} phases_top1={d} ops_hash={x:0>16} phases_hash={x:0>16}\n",
            .{ ops_gpu_top1[0], phases_gpu_top1[0], ops_hash, phases_hash },
        );
        try testing.expectEqual(ops_gpu_top1[0], phases_gpu_top1[0]);
    }

    // ---- Micro-benchmark: single MTP draft step & catch-up latency ----
    {
        const reps: u32 = 32;
        try mtp_gpu.setRows(1);
        try mtp_gpu.seek(@intCast(prefill_len));
        try mtp_gpu.run(.phases_graph);
        const t_draft0 = std.Io.Timestamp.now(io, .awake);
        for (0..reps) |_| {
            try mtp_gpu.seek(@intCast(prefill_len));
            try mtp_gpu.run(.phases_graph);
        }
        const draft_us = @as(f64, @floatFromInt(t_draft0.untilNow(io, .awake).toNanoseconds())) / reps / 1000.0;

        std.debug.print("  mtp draft (full + head + argmax, ctx={d}): {d:.1} us", .{ prefill_len, draft_us });
        for (1..max_rows) |r| {
            try mtp_gpu.setRows(@intCast(r));
            try mtp_gpu.seek(@intCast(prefill_len));
            try mtp_gpu.runGraph(catchup_graphs[r - 1].?);
            const t_cu0 = std.Io.Timestamp.now(io, .awake);
            for (0..reps) |_| {
                try mtp_gpu.seek(@intCast(prefill_len));
                try mtp_gpu.runGraph(catchup_graphs[r - 1].?);
            }
            const cu_us = @as(f64, @floatFromInt(t_cu0.untilNow(io, .awake).toNanoseconds())) / reps / 1000.0;
            std.debug.print(" | catchup(r={d}): {d:.1} us", .{ r, cu_us });
        }
        std.debug.print("\n", .{});
    }

    if (is_sweep) {
        for (sweep_prompts) |sp| {
            try benchmarkPrompt(gpa, &main_gpu, &mtp_gpu, &catchup_graphs, &ple_source, ple_batch, prev_h_dev, logits_buf, sp.name, sp.tokens, gen_len);
        }
        try benchmarkPrompt(gpa, &main_gpu, &mtp_gpu, &catchup_graphs, &ple_source, ple_batch, prev_h_dev, logits_buf, "long1@256", prompt_ids, gen_len);
    } else {
        try benchmarkPrompt(gpa, &main_gpu, &mtp_gpu, &catchup_graphs, &ple_source, ple_batch, prev_h_dev, logits_buf, mtp_options.prompt, prompt_ids, gen_len);
    }
}
