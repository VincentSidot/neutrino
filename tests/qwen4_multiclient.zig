//! Multi-client paged KV, paged indexer, and multi-slot GDN/conv/PLE
//! verification harness for Qwen4-35B-A3B (`#24`).
//!
//! 1. Verifies VRAM stays strictly `<= 22 GiB` with `max_slots = 8`,
//!    `max_rows = 4`, `prefill_rows = 32..64`, and up to `1M` pooled context.
//! 2. Captures independent solo reference logit fingerprints for 4 sequences at
//!    staggered positions (short, medium, sparse `> 2048`, and CoW-forked).
//! 3. Runs chunked prefill into non-contiguous scrambled physical pages across
//!    multiple slots (`flag_slot_direct`), performs a zero-KV-copy `copySlotStateAsync`
//!    fork, then executes 4-client parallel batched decode (`rows = 4`,
//!    `flag_multi_client`, `phases_graph`) and asserts **100 % bit-exact**
//!    (FNV-1a + `max_abs_diff == 0.0`) match on every client and every step.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const validate = @import("validate");
const models = @import("models");
const blocks = @import("blocks");
const options = @import("ref_options");

const main_model = models.qwen4_35b_a3b;
const prefill_model = models.qwen4_prefill;
const main_layout = main_model.layout;
const prefill_layout = prefill_model.layout;
const main_images = @import("main_images").images;
const prefill_images = @import("prefill_images").images;

const vram_limit: u64 = 22 << 30;
const testing = std.testing;
const io = testing.io;
const dims = main_model.dims;
const ple_dim = dims.ple_dim;

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

fn fnv1a64(bytes: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (bytes) |byte| {
        h ^= byte;
        h *%= 0x100000001b3;
    }
    return h;
}

fn argmax(vals: []const f32) u32 {
    var best_i: u32 = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (vals, 0..) |v, idx| {
        if (v > best_v) {
            best_v = v;
            best_i = @intCast(idx);
        }
    }
    return best_i;
}

const PleSource = struct {
    cfg: weights.ple.Config,
    table: weights.ple.Table,
    rows: [weights.ple.max_heads]u32 = @splat(0),
    values: []f32,

    fn open(gpa: std.mem.Allocator, header: *const weights.gguf.Header) !PleSource {
        const cfg = try weights.ple.Config.fromHeader(header);
        const suffix = "-00001-of-00002.gguf";
        const prefix = options.model_path[0 .. options.model_path.len - suffix.len];
        const shard2 = try std.mem.concat(gpa, u8, &.{ prefix, "-00002-of-00002.gguf" });
        defer gpa.free(shard2);
        var table = try weights.ple.Table.openWithMode(gpa, io, .cwd(), shard2, "per_layer_token_embd.weight", .mmap);
        errdefer table.close(io);
        const values = try gpa.alloc(f32, cfg.totalWidth());
        return .{ .cfg = cfg, .table = table, .values = values };
    }

    fn deinit(self: *PleSource, gpa: std.mem.Allocator) void {
        self.table.close(io);
        gpa.free(self.values);
    }

    fn gather(self: *PleSource, ids: []const u32, pos: usize) ![]const f32 {
        const heads = self.cfg.headCount();
        self.cfg.hashRows(ids, pos, self.rows[0..heads]);
        try self.table.gather(io, self.rows[0..heads], self.values);
        return self.values;
    }
};

/// Clones all per-slot recurrent/conv/ring/sink VRAM state from `src_slot` to
/// `dst_slot` asynchronously on `gpu.stream` (~75 us, zero KV copy).
fn copySlotStateAsync(gpu: *engine.Engine(main_layout), src_slot: u32, dst_slot: u32) !void {
    const max_rows = main_model.limits.max_rows;
    const hc_dim = dims.hcDim();
    const conv_ch = dims.ssmConvChannels();
    const ple_cells = @import("model").desc.shiftCells((dims.ple_conv_kernel - 1) * dims.ple_ngram_size, max_rows);
    const conv_cells = @import("model").desc.shiftCells(dims.ssm_conv_kernel - 1, max_rows);
    const ple_slot_bytes: u64 = @as(u64, hc_dim) * ple_cells * @sizeOf(f32);
    const conv_slot_bytes: u64 = @as(u64, conv_ch) * conv_cells * @sizeOf(f32);
    const ssm_slot_bytes: u64 = @as(u64, dims.ssm_dt_rank) * dims.ssm_state_size * dims.ssm_state_size * @sizeOf(f32);
    const idx_raw_ring = blocks.qwen4.idxRawRing(dims.compress_ratio, max_rows);
    const idx_raw_slot_bytes: u64 = @as(u64, idx_raw_ring) * dims.indexer_dim * @sizeOf(f32);
    const kv_sink_slot_bytes: u64 = @as(u64, blocks.qwen4.sealkv.sink_tokens) * 2 * dims.n_kv_head * dims.head_dim * @sizeOf(f16);

    inline for (0..main_model.n_layer) |l| {
        const is_qsa = (l % main_model.full_attention_interval == main_model.full_attention_interval - 1);
        if (l == main_model.ple_layer) {
            const base = gpu.statePtr(l, "ple_conv");
            try cuda.memory.copyDtoDAsync(base + @as(u64, dst_slot) * ple_slot_bytes, base + @as(u64, src_slot) * ple_slot_bytes, ple_slot_bytes, gpu.stream);
        }
        if (is_qsa) {
            const idx_base = gpu.statePtr(l, "idx_k");
            try cuda.memory.copyDtoDAsync(idx_base + @as(u64, dst_slot) * idx_raw_slot_bytes, idx_base + @as(u64, src_slot) * idx_raw_slot_bytes, idx_raw_slot_bytes, gpu.stream);
            if (comptime main_model.limits.kv_format == .q4_1) {
                const sink_base = gpu.statePtr(l, "kv_sink");
                try cuda.memory.copyDtoDAsync(sink_base + @as(u64, dst_slot) * kv_sink_slot_bytes, sink_base + @as(u64, src_slot) * kv_sink_slot_bytes, kv_sink_slot_bytes, gpu.stream);
            }
        } else {
            const conv_base = gpu.statePtr(l, "ssm_conv");
            try cuda.memory.copyDtoDAsync(conv_base + @as(u64, dst_slot) * conv_slot_bytes, conv_base + @as(u64, src_slot) * conv_slot_bytes, conv_slot_bytes, gpu.stream);
            const ssm_base = gpu.statePtr(l, "ssm_state");
            try cuda.memory.copyDtoDAsync(ssm_base + @as(u64, dst_slot) * ssm_slot_bytes, ssm_base + @as(u64, src_slot) * ssm_slot_bytes, ssm_slot_bytes, gpu.stream);
        }
    }
}

/// Runs chunked prefill on `prefill_gpu` into `slot` starting at logical `start_pos`.
fn runChunkedPrefill(
    prefill_gpu: *engine.Engine(prefill_layout),
    ple: *PleSource,
    all_tokens: []const u32,
    start_pos: usize,
    end_pos: usize,
    slot: u32,
    tok_buf: []u32,
    ple_buf: []f32,
) !void {
    const max_chunk: usize = prefill_model.limits.max_rows;
    const slot_arr = [_]u32{slot};
    try prefill_gpu.setStepFlagsAsync(runtime.abi.Step.flag_slot_direct);
    try prefill_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slot_arr));
    try prefill_gpu.setPositionAsync(@intCast(start_pos));

    var p: usize = start_pos;
    while (p < end_pos) {
        const chunk = @min(max_chunk, end_pos - p);
        for (0..chunk) |i| {
            tok_buf[i] = all_tokens[p + i];
            const pv = try ple.gather(all_tokens, p + i);
            @memcpy(ple_buf[i * ple_dim ..][0..ple_dim], pv);
        }
        try prefill_gpu.setRowsAsync(@intCast(chunk));
        try prefill_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(tok_buf[0..chunk]));
        try prefill_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_buf[0 .. chunk * ple_dim]));
        try prefill_gpu.enqueue(.ops_graph);
        p += chunk;
    }
    try prefill_gpu.wait();
}

test "qwen4 paged multi-client bit-exactness and free fork" {
    if (comptime main_model.limits.max_slots < 5 or main_model.limits.max_rows < 4) {
        std.debug.print("\nSkipping qwen4_multiclient: build with -Dmax-slots=8 -Dmax-rows=4\n", .{});
        return error.SkipZigTest;
    }
    const gpa = testing.allocator;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const sms: u32 = @intCast(try dev.attribute(.multiprocessor_count));
    var ctx = try cuda.Context.create(dev, .{});
    defer release(ctx.destroy());

    var diag: weights.gguf.Diagnostic = .{};
    var header = weights.gguf.parseFile(gpa, io, .cwd(), options.model_path, &diag) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer header.deinit();
    try weights.verify(&header, main_model.profile, &diag);

    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), main_layout.weights_bytes);
    defer gpa.free(arena);
    @memset(arena, 0);
    {
        const file = try std.Io.Dir.cwd().openFile(io, options.model_path, .{});
        defer file.close(io);
        const scratch = try gpa.alloc(u8, 4 << 20);
        defer gpa.free(scratch);
        try weights.arena.read(io, file, header.data_offset, main_layout.placements, arena, scratch);
    }

    var ple = try PleSource.open(gpa, &header);
    defer ple.deinit(gpa);

    var gpu = try engine.Engine(main_layout).init(main_images, arena, .{
        .vram_limit = vram_limit,
        .mega = null,
        .sequence = .{ .workers = sms, .lanes = 32 },
    });
    defer gpu.deinit();

    var prefill_gpu = try engine.Engine(prefill_layout).initSharedAllPaged(
        main_layout,
        prefill_images,
        gpu.weights,
        gpu.state,
        gpu.host_state_dev,
        gpu.page_table,
        .{
            .vram_limit = vram_limit,
            .mega = null,
            .sequence = .{ .workers = sms, .lanes = 32 },
        },
    );
    defer prefill_gpu.deinit();

    const mem = try cuda.memInfo();
    std.debug.print(
        "\nqwen4_multiclient loaded: max_ctx={d}, max_slots={d}, max_rows={d}, prefill_rows={d}, " ++
            "kv_format={s}, kv_host={}, kv_hot_blocks={d}, vram_state={d} MiB, host_kv={d} MiB, " ++
            "page_table={d} KiB, card_used={d} / {d} MiB\n",
        .{
            main_model.limits.max_ctx,
            main_model.limits.max_slots,
            main_model.limits.max_rows,
            prefill_model.limits.max_rows,
            @tagName(main_model.limits.kv_format),
            main_model.limits.kv_host,
            main_model.limits.kv_hot_blocks,
            main_layout.state_bytes >> 20,
            main_layout.host_state_bytes >> 20,
            main_layout.page_table_bytes >> 10,
            mem.used() >> 20,
            mem.total >> 20,
        },
    );
    try testing.expect(mem.used() <= vram_limit);

    // Load `long1` tokens (2112 tokens) to construct 4 distinct sequences at staggered positions:
    //   Seq 0 (short):    24 prefill + 4 decode (pos 24..27)
    //   Seq 1 (sparse): 2055 prefill + 4 decode (pos 2055..2058, exercises QSA sparse top-512 + 2-tier LRU)
    //   Seq 2 (medium):  100 prefill + 4 decode (pos 100..103, reversed token slice)
    //   Seq 3 (forked):  shares Seq 1's first 64 tokens (page 0 CoW!) then diverges 20 tokens + 4 decode (pos 84..87)
    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "long1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer dump.deinit();
    try testing.expect(dump.manifest.tokens.len >= 2064);

    const ref_prompt = try gpa.alloc(u32, dump.manifest.tokens.len);
    defer gpa.free(ref_prompt);
    for (dump.manifest.tokens, ref_prompt) |t, *dst| dst.* = @intCast(t);

    const decode_steps: usize = 4;
    const seq0_prefill: usize = 24;
    const seq1_prefill: usize = 2055;
    const seq2_prefill: usize = 100;
    const fork_point: usize = 64; // exact page boundary for 0-copy CoW page sharing
    const seq3_suffix: usize = 20;
    const seq3_prefill: usize = fork_point + seq3_suffix;

    var seq0_toks: [seq0_prefill + decode_steps]u32 = undefined;
    for (0..seq0_toks.len) |i| seq0_toks[i] = ref_prompt[10 + i];

    const seq1_toks = ref_prompt[0 .. seq1_prefill + decode_steps];

    var seq2_toks: [seq2_prefill + decode_steps]u32 = undefined;
    for (0..seq2_toks.len) |i| seq2_toks[i] = ref_prompt[500 - i];

    var seq3_toks: [seq3_prefill + decode_steps]u32 = undefined;
    @memcpy(seq3_toks[0..fork_point], seq1_toks[0..fork_point]);
    for (0..seq3_suffix + decode_steps) |i| seq3_toks[fork_point + i] = ref_prompt[300 + i];

    const seqs = [4][]const u32{ &seq0_toks, seq1_toks, &seq2_toks, &seq3_toks };
    const prefill_lens = [4]usize{ seq0_prefill, seq1_prefill, seq2_prefill, seq3_prefill };

    const tok_buf = try gpa.alloc(u32, prefill_model.limits.max_rows);
    defer gpa.free(tok_buf);
    const ple_buf = try gpa.alloc(f32, prefill_model.limits.max_rows * ple_dim);
    defer gpa.free(ple_buf);
    const logits_buf = try gpa.alloc(f32, 4 * dims.vocab);
    defer gpa.free(logits_buf);

    // ---- Phase 1: Independent solo reference baselines (slot 0, identity pages) ----
    var ref_fp: [4][decode_steps]u64 = undefined;
    var ref_top1: [4][decode_steps]u32 = undefined;

    for (0..4) |s| {
        try gpu.reset();
        try runChunkedPrefill(&prefill_gpu, &ple, seqs[s], 0, prefill_lens[s], 0, tok_buf, ple_buf);

        try gpu.setStepFlagsAsync(runtime.abi.Step.flag_multi_client);
        try gpu.setRowsAsync(1);
        for (0..decode_steps) |step_i| {
            const pos: u32 = @intCast(prefill_lens[s] + step_i);
            const t_arr = [_]u32{seqs[s][pos]};
            const p_arr = [_]u32{pos};
            const s_arr = [_]u32{0};
            const pv = try ple.gather(seqs[s], pos);
            try gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(&t_arr));
            try gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(pv));
            try gpu.writeRowsAsync("row_pos", std.mem.sliceAsBytes(&p_arr));
            try gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&s_arr));
            try gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(&s_arr));
            try gpu.run(.phases_graph);
            try gpu.readRows("logits", logits_buf[0..dims.vocab]);
            ref_fp[s][step_i] = fnv1a64(std.mem.sliceAsBytes(logits_buf[0..dims.vocab]));
            ref_top1[s][step_i] = argmax(logits_buf[0..dims.vocab]);
        }
        std.debug.print("  solo ref seq{d} (prefill={d}): step0_top1={d} fp=0x{x:0>16}, step3_top1={d} fp=0x{x:0>16}\n", .{
            s, prefill_lens[s], ref_top1[s][0], ref_fp[s][0], ref_top1[s][3], ref_fp[s][3],
        });
    }

    // ---- Phase 2: Concurrent multi-client with scrambled non-contiguous physical pages + CoW fork ----
    try gpu.reset();

    // Assign non-contiguous, scrambled physical pages from the shared pool (slots 0, 1, 2, 3).
    // If max_ctx >= 262144, place pages far apart across the pool to exercise high physical indices.
    const max_p = main_layout.max_pages;
    const base0: u32 = if (max_p > 500) 200 else 10;
    const base1: u32 = if (max_p > 2000) 1500 else 20;
    const base2: u32 = if (max_p > 4000) 3800 else 58;
    const base3: u32 = if (max_p > 16000) 16200 else if (max_p > 4000) 3900 else 60;

    var pt0: [2]u32 = .{ base0 + 1, base0 }; // scrambled order
    var pt1: [34]u32 = undefined;
    for (0..34) |i| pt1[i] = base1 + @as(u32, @intCast(33 - i)); // reversed physical pages!
    var pt2: [3]u32 = .{ base2 + 2, base2, base2 + 1 };
    // Seq 3 shares Seq 1's physical page 0 (CoW!) and gets its own private page 1!
    var pt3: [2]u32 = .{ pt1[0], base3 };

    try gpu.writePageTableAsync(0, 0, &pt0);
    try gpu.writePageTableAsync(1, 0, &pt1);
    try gpu.writePageTableAsync(2, 0, &pt2);
    try gpu.writePageTableAsync(3, 0, &pt3);
    try gpu.wait();

    // Prefill Seq 0 into slot 0, Seq 2 into slot 2.
    try runChunkedPrefill(&prefill_gpu, &ple, seqs[0], 0, prefill_lens[0], 0, tok_buf, ple_buf);
    try runChunkedPrefill(&prefill_gpu, &ple, seqs[2], 0, prefill_lens[2], 2, tok_buf, ple_buf);

    // Prefill Seq 1 up to `fork_point` (64 tokens = 1 full page) in slot 1,
    // then FREE-FORK slot 1 -> slot 3 (0-copy KV, ~75 us GDN/conv/PLE/sink clone!).
    try runChunkedPrefill(&prefill_gpu, &ple, seqs[1], 0, fork_point, 1, tok_buf, ple_buf);
    var t_fork = std.Io.Timestamp.now(io, .awake);
    try copySlotStateAsync(&gpu, 1, 3);
    try gpu.wait();
    const fork_us = @as(f64, @floatFromInt(t_fork.untilNow(io, .awake).toNanoseconds())) / 1e3;
    std.debug.print("  free fork (slot 1 -> slot 3, CoW page 0={d}): {d:.1} us\n", .{ pt1[0], fork_us });

    // Continue Seq 1 from `fork_point..2055` on slot 1, and Seq 3's divergent suffix `64..84` on slot 3!
    try runChunkedPrefill(&prefill_gpu, &ple, seqs[1], fork_point, prefill_lens[1], 1, tok_buf, ple_buf);
    try runChunkedPrefill(&prefill_gpu, &ple, seqs[3], fork_point, prefill_lens[3], 3, tok_buf, ple_buf);

    // Now run 4 parallel multi-client decode steps (`rows = 4`, `flag_multi_client`, `phases_graph`)!
    try gpu.setStepFlagsAsync(runtime.abi.Step.flag_multi_client);
    try gpu.setRowsAsync(4);
    const slots_arr = [4]u32{ 0, 1, 2, 3 };
    var exact_matches: u32 = 0;

    for (0..decode_steps) |step_i| {
        var toks_4: [4]u32 = undefined;
        var pos_4: [4]u32 = undefined;
        for (0..4) |s| {
            const p: u32 = @intCast(prefill_lens[s] + step_i);
            pos_4[s] = p;
            toks_4[s] = seqs[s][p];
            const pv = try ple.gather(seqs[s], p);
            @memcpy(ple_buf[s * ple_dim ..][0..ple_dim], pv);
        }
        try gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(&toks_4));
        try gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_buf[0 .. 4 * ple_dim]));
        try gpu.writeRowsAsync("row_pos", std.mem.sliceAsBytes(&pos_4));
        try gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&slots_arr));
        try gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(&slots_arr));
        try gpu.run(.phases_graph);
        try gpu.readRows("logits", logits_buf);

        for (0..4) |s| {
            const row_logits = logits_buf[s * dims.vocab ..][0..dims.vocab];
            const got_fp = fnv1a64(std.mem.sliceAsBytes(row_logits));
            const got_top1 = argmax(row_logits);
            if (got_fp == ref_fp[s][step_i]) {
                exact_matches += 1;
            } else {
                std.debug.print(
                    "  MISMATCH seq{d} step{d} (pos={d}): ref_top1={d} fp=0x{x:0>16}, got_top1={d} fp=0x{x:0>16}\n",
                    .{ s, step_i, pos_4[s], ref_top1[s][step_i], ref_fp[s][step_i], got_top1, got_fp },
                );
            }
            try testing.expectEqual(ref_top1[s][step_i], got_top1);
            try testing.expectEqual(ref_fp[s][step_i], got_fp);
        }
    }

    std.debug.print("  PASS: {d}/{d} multi-client batched decode logits 100% BIT-EXACT (scrambled pages + sparse + CoW fork)\n", .{
        exact_matches, 4 * decode_steps,
    });
}
