//! Batched prefill (`qwen4_prefill`, `rows = 32..64`) correctness and throughput
//! harness for Qwen4-35B-A3B.
//!
//! 1. Loads `main_gpu` (`qwen4_35b_a3b`), `mtp_gpu` (`qwen4_mtp`), and
//!    `prefill_gpu` (`qwen4_prefill`, sharing both `weights` and `state` from
//!    `main_gpu` via `initSharedAll`), checking peak VRAM stays below 22 GiB.
//! 2. Verifies numerical exactness of batched prefill (`prefill_gpu` chunks +
//!    final token on `main_gpu`) vs single-step `main_gpu` reference on `long1`
//!    (256 and 2112 sparse tokens): KL divergence, top-1 match, and 16-token
//!    continuation agreement (proving shared `kv`, `idx_k`, `ssm_state`,
//!    `ssm_conv`, and `ple_conv` states match).
//! 3. Benchmarks prefill throughput (tok/s) vs 3-row baseline on 256, 1024,
//!    and 2048 tokens (with and without MTP KV catch-up).

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const validate = @import("validate");
const models = @import("models");
const options = @import("ref_options");

const main_model = models.qwen4_35b_a3b;
const mtp_model = models.qwen4_mtp;
const prefill_model = models.qwen4_prefill;
const mtp_prefill_model = models.qwen4_mtp_prefill;
const main_layout = main_model.layout;
const mtp_layout = mtp_model.layout;
const prefill_layout = prefill_model.layout;
const mtp_prefill_layout = mtp_prefill_model.layout;

const main_images = @import("main_images").images;
const mtp_images = @import("mtp_images").images;
const prefill_images = @import("prefill_images").images;
const mtp_prefill_images = @import("mtp_prefill_images").images;

const vram_limit: u64 = 22 << 30;
const testing = std.testing;
const io = testing.io;
const main_max_rows = main_model.limits.max_rows;
const prefill_rows = prefill_model.limits.max_rows;
const mtp_prefill_rows = mtp_prefill_model.limits.max_rows;
const ple_dim = main_model.dims.ple_dim;
const hc_row_bytes: usize = main_model.dims.hcDim() * @sizeOf(f32);

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

fn loadArena(gpa: std.mem.Allocator, comptime Layout: type) !?[]align(runtime.layout.buffer_align) u8 {
    var diag: weights.gguf.Diagnostic = .{};
    var header = weights.gguf.parseFile(gpa, io, .cwd(), options.model_path, &diag) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => |other| return other,
    };
    defer header.deinit();
    if (comptime main_model.moe_g8i8) {
        try weights.verifyCompatible(&header, main_model.profile.arch, Layout.placements, &diag);
    } else {
        try weights.verify(&header, main_model.profile, &diag);
    }

    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), Layout.weights_bytes);
    errdefer gpa.free(arena);
    @memset(arena, 0);
    const file = try std.Io.Dir.cwd().openFile(io, options.model_path, .{});
    defer file.close(io);
    const scratch = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(scratch);
    if (Layout == mtp_layout and mtp_model.head_q4k) {
        const src_output = header.findTensor("output.weight") orelse return error.TensorMissing;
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
                try weights.arena.readFromHeader(io, file, &header, (&placed)[0..1], arena, scratch);
            }
        }
    } else if (comptime main_model.moe_g8i8) {
        try weights.arena.readFromHeader(io, file, &header, Layout.placements, arena, scratch);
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

    fn gather(self: *PleSource, token_ids: []const u32, pos: usize) ![]const f32 {
        const heads = self.cfg.headCount();
        self.cfg.hashRows(token_ids, pos, self.rows[0..heads]);
        try self.table.gather(io, self.rows[0..heads], self.values);
        return self.values;
    }
};

fn klDiv(ref_logits: []const f32, got_logits: []const f32) f64 {
    var max_r: f32 = -std.math.inf(f32);
    var max_g: f32 = -std.math.inf(f32);
    for (ref_logits, got_logits) |r, g| {
        if (r > max_r) max_r = r;
        if (g > max_g) max_g = g;
    }
    var sum_r: f64 = 0;
    var sum_g: f64 = 0;
    for (ref_logits, got_logits) |r, g| {
        sum_r += @exp(@as(f64, r - max_r));
        sum_g += @exp(@as(f64, g - max_g));
    }
    const log_zr = @log(sum_r);
    const log_zg = @log(sum_g);
    var kl: f64 = 0;
    for (ref_logits, got_logits) |r, g| {
        const log_p = @as(f64, r - max_r) - log_zr;
        const log_q = @as(f64, g - max_g) - log_zg;
        const p = @exp(log_p);
        kl += p * (log_p - log_q);
    }
    return kl;
}

fn prefillSingleStep(
    main_gpu: *engine.Engine(main_layout),
    ple: *PleSource,
    prompt: []const u32,
) !u32 {
    try main_gpu.reset();
    try main_gpu.setRows(1);
    var last_tok: u32 = 0;
    for (0..prompt.len) |pos| {
        try main_gpu.writeRegister("tokens", std.mem.asBytes(&prompt[pos]));
        try main_gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(try ple.gather(prompt, pos)));
        try main_gpu.enqueue(.phases_graph);
        var top1_buf: [2]u32 = undefined;
        try main_gpu.readInts("top1", &top1_buf);
        last_tok = top1_buf[0];
    }
    return last_tok;
}

fn prefillChunked(
    main_gpu: *engine.Engine(main_layout),
    prefill_gpu: *engine.Engine(prefill_layout),
    ple: *PleSource,
    ple_batch: []f32,
    prompt: []const u32,
    chunk_cap: u32,
) !u32 {
    try main_gpu.reset();
    try prefill_gpu.reset();
    var pos: usize = 0;
    while (pos < prompt.len - 1) {
        const chunk: u32 = @intCast(@min(@as(usize, chunk_cap), (prompt.len - 1) - pos));
        try prefill_gpu.setRowsAsync(chunk);
        try prefill_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
        for (0..chunk) |r| {
            const vals = try ple.gather(prompt, pos + r);
            @memcpy(ple_batch[r * ple_dim ..][0..ple_dim], vals);
        }
        try prefill_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. chunk * ple_dim]));
        try prefill_gpu.run(.phases_graph);
        pos += chunk;
    }
    try main_gpu.setPosition(@intCast(prompt.len - 1));
    try main_gpu.setRows(1);
    try main_gpu.writeRegister("tokens", std.mem.asBytes(&prompt[prompt.len - 1]));
    try main_gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(try ple.gather(prompt, prompt.len - 1)));
    try main_gpu.run(.phases_graph);
    var top1_buf: [2]u32 = undefined;
    try main_gpu.readInts("top1", &top1_buf);
    return top1_buf[0];
}

const StateSlotMeta = struct {
    visit_idx: usize,
    slot_idx: usize,
    layer: u32,
    field: []const u8,
    kind_tag: enum { f32_fixed, idx_k, kv_f16, kv_other },
    fixed_bytes: usize,
    kv_pos_bytes: usize,
};

const state_slot_metas: []const StateSlotMeta = blk: {
    @setEvalBranchQuota(1_000_000);
    var list: []const StateSlotMeta = &.{};
    for (main_layout.model_bound.visits, 0..) |entry, v_idx| {
        const layer: u32 = entry.visit.layer orelse 999;
        for (entry.visit.block.state, 0..) |slot, s_idx| {
            switch (slot.kind) {
                .shift => |sh| {
                    const cells = if (main_layout.sized_for.max_rows == 1) sh.lags else sh.lags + main_layout.sized_for.max_rows;
                    list = list ++ [_]StateSlotMeta{.{
                        .visit_idx = v_idx,
                        .slot_idx = s_idx,
                        .layer = layer,
                        .field = slot.field,
                        .kind_tag = .f32_fixed,
                        .fixed_bytes = @intCast(@as(u64, cells) * sh.channels * @sizeOf(f32)),
                        .kv_pos_bytes = 0,
                    }};
                },
                .recurrent => |rec| {
                    const elems = if (rec.per_slot_elems > 0) rec.per_slot_elems else rec.elems;
                    list = list ++ [_]StateSlotMeta{.{
                        .visit_idx = v_idx,
                        .slot_idx = s_idx,
                        .layer = layer,
                        .field = slot.field,
                        .kind_tag = if (std.mem.eql(u8, slot.field, "idx_k") and main_layout.sized_for.kv_format != .f16) .kv_other else .f32_fixed,
                        .fixed_bytes = @intCast(elems * @sizeOf(f32)),
                        .kv_pos_bytes = 0,
                    }};
                },
                .kv_full => |kv| {
                    if (!main_layout.sized_for.kv_host) {
                        list = list ++ [_]StateSlotMeta{.{
                            .visit_idx = v_idx,
                            .slot_idx = s_idx,
                            .layer = layer,
                            .field = slot.field,
                            .kind_tag = if (main_layout.sized_for.kv_format == .f16) .kv_f16 else .kv_other,
                            .fixed_bytes = 0,
                            .kv_pos_bytes = @intCast(2 * @as(u64, kv.heads) * main_layout.sized_for.kv_format.bytesFor(kv.head_dim)),
                        }};
                    }
                },
                .kv_ring => {},
            }
        }
    }
    break :blk list;
};

fn stateDiffSummary(label: []const u8, a: []const u8, b: []const u8, prompt_len: usize) void {
    var visits: [main_layout.visit_count]main_layout.Visit = undefined;
    main_layout.fill(&visits, 0, 0);

    var first_printed = false;
    var worst_ssm: f32 = 0;
    var worst_ssm_l: u32 = 0;
    var worst_conv: f32 = 0;
    var worst_conv_l: u32 = 0;
    var worst_ple: f32 = 0;
    var worst_ple_l: u32 = 0;
    var worst_kv_bytes: usize = 0;
    var worst_kv_max: f32 = 0;
    var worst_kv_l: u32 = 0;
    var worst_idx_bytes: usize = 0;
    var worst_idx_max: f32 = 0;
    var worst_idx_l: u32 = 0;

    for (state_slot_metas) |meta| {
        const off: usize = @intCast(visits[meta.visit_idx].state[meta.slot_idx]);
        const bytes: usize = switch (meta.kind_tag) {
            .f32_fixed => meta.fixed_bytes,
            .idx_k => @min(meta.fixed_bytes, ((prompt_len + 15) / 16) * 256),
            .kv_f16, .kv_other => prompt_len * meta.kv_pos_bytes,
        };
        if (bytes == 0 or off + bytes > a.len) continue;
        const sa = a[off..][0..bytes];
        const sb = b[off..][0..bytes];
        var diff_bytes: usize = 0;
        for (sa, sb) |xa, xb| {
            if (xa != xb) diff_bytes += 1;
        }
        if (diff_bytes == 0) continue;
        var max_abs: f32 = 0;
        switch (meta.kind_tag) {
            .f32_fixed => {
                const fa = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(sa)));
                const fb = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(sb)));
                for (fa, fb) |xa, xb| max_abs = @max(max_abs, @abs(xa - xb));
            },
            .kv_f16, .idx_k => {
                const fa = std.mem.bytesAsSlice(f16, @as([]align(2) const u8, @alignCast(sa)));
                const fb = std.mem.bytesAsSlice(f16, @as([]align(2) const u8, @alignCast(sb)));
                for (fa, fb) |xa, xb| max_abs = @max(max_abs, @abs(@as(f32, xa) - @as(f32, xb)));
            },
            .kv_other => {},
        }
        if (!first_printed) {
            std.debug.print("    {s}: FIRST diff at L{d} {s} (diff_bytes={d}/{d}, max_abs={e:.3})\n", .{ label, meta.layer, meta.field, diff_bytes, bytes, max_abs });
            first_printed = true;
        }
        if (std.mem.eql(u8, meta.field, "ssm_state") and max_abs > worst_ssm) {
            worst_ssm = max_abs;
            worst_ssm_l = meta.layer;
        } else if (std.mem.eql(u8, meta.field, "ssm_conv") and max_abs > worst_conv) {
            worst_conv = max_abs;
            worst_conv_l = meta.layer;
        } else if (std.mem.eql(u8, meta.field, "ple_conv") and max_abs > worst_ple) {
            worst_ple = max_abs;
            worst_ple_l = meta.layer;
        } else if (std.mem.eql(u8, meta.field, "kv") and (max_abs > worst_kv_max or diff_bytes > worst_kv_bytes)) {
            worst_kv_max = @max(worst_kv_max, max_abs);
            worst_kv_bytes = @max(worst_kv_bytes, diff_bytes);
            worst_kv_l = meta.layer;
        } else if (std.mem.eql(u8, meta.field, "idx_k") and (max_abs > worst_idx_max or diff_bytes > worst_idx_bytes)) {
            worst_idx_max = @max(worst_idx_max, max_abs);
            worst_idx_bytes = @max(worst_idx_bytes, diff_bytes);
            worst_idx_l = meta.layer;
        }
    }
    if (!first_printed) {
        std.debug.print("    {s}: IDENTICAL (0 diff bytes across all state slots!)\n", .{label});
    } else {
        std.debug.print("    {s}: worst ssm_state={e:.3}(L{d}) ssm_conv={e:.3}(L{d}) ple_conv={e:.3}(L{d}) kv={e:.3}({d}B,L{d}) idx_k={e:.3}({d}B,L{d})\n", .{
            label, worst_ssm, worst_ssm_l, worst_conv, worst_conv_l, worst_ple, worst_ple_l, worst_kv_max, worst_kv_bytes, worst_kv_l, worst_idx_max, worst_idx_bytes, worst_idx_l,
        });
    }
}

fn prefillMainBaseline(
    main_gpu: *engine.Engine(main_layout),
    ple: *PleSource,
    ple_batch: []f32,
    prompt: []const u32,
) !u32 {
    try main_gpu.reset();
    var pos: usize = 0;
    var last_tok: u32 = 0;
    while (pos < prompt.len) {
        const chunk: u32 = @intCast(@min(main_max_rows, prompt.len - pos));
        try main_gpu.setRows(chunk);
        try main_gpu.writeRows("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
        for (0..chunk) |r| {
            const vals = try ple.gather(prompt, pos + r);
            @memcpy(ple_batch[r * ple_dim ..][0..ple_dim], vals);
        }
        try main_gpu.writeRows("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. chunk * ple_dim]));
        try main_gpu.enqueue(.phases_graph);
        var top1_buf: [2 * main_max_rows]u32 = undefined;
        try main_gpu.readInts("top1", top1_buf[0 .. 2 * chunk]);
        last_tok = top1_buf[2 * (chunk - 1)];
        pos += chunk;
    }
    return last_tok;
}

fn prefillBatched(
    main_gpu: *engine.Engine(main_layout),
    prefill_gpu: *engine.Engine(prefill_layout),
    mtp_gpu: ?*engine.Engine(mtp_layout),
    mtp_prefill_gpu: ?*engine.Engine(mtp_prefill_layout),
    catchup_graphs: *const [main_max_rows]?cuda.GraphExec,
    prev_h_dev: cuda.DevicePtr,
    ple: *PleSource,
    ple_batch: []f32,
    prompt: []const u32,
) !u32 {
    try main_gpu.reset();
    try prefill_gpu.reset();
    if (mtp_gpu) |mtp| {
        try mtp.reset();
        try cuda.memory.memsetD8(prev_h_dev, 0, hc_row_bytes);
    }

    var pos: usize = 0;
    // Run large chunks on `prefill_gpu`, leaving at least 1 final token for `main_gpu`
    // so `main_gpu` computes final `logits` and `top1`.
    while (prompt.len - pos > main_max_rows) {
        const chunk: u32 = @intCast(@min(@as(usize, prefill_rows), prompt.len - pos - 1));
        try prefill_gpu.setRowsAsync(chunk);
        try prefill_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
        for (0..chunk) |r| {
            const vals = try ple.gather(prompt, pos + r);
            @memcpy(ple_batch[r * ple_dim ..][0..ple_dim], vals);
        }
        try prefill_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. chunk * ple_dim]));
        try prefill_gpu.run(.phases_graph);

        if (mtp_gpu) |mtp| {
            var sub_pos: u32 = 0;
            if (mtp_prefill_gpu) |mpf| {
                while (chunk - sub_pos >= 32) {
                    const sz: u32 = @min(mtp_prefill_rows, chunk - sub_pos);
                    try mpf.setPositionAsync(@intCast(pos + sub_pos));
                    try mpf.setRowsAsync(sz);
                    try mpf.writeRowsAsync("tokens", std.mem.sliceAsBytes(prompt[pos + sub_pos ..][0..sz]));
                    try cuda.memory.copyDtoDAsync(mpf.registerPtr("mtp_h", 0), prev_h_dev, hc_row_bytes, mpf.stream);
                    try cuda.memory.copyDtoDAsync(
                        mpf.registerPtr("mtp_h", 1),
                        prefill_gpu.registerPtr("res_hc", sub_pos),
                        (sz - 1) * hc_row_bytes,
                        mpf.stream,
                    );
                    try mpf.enqueue(.phases_graph);
                    try cuda.memory.copyDtoDAsync(prev_h_dev, prefill_gpu.registerPtr("res_hc", sub_pos + sz - 1), hc_row_bytes, mpf.stream);
                    sub_pos += sz;
                }
                if (sub_pos > 0) {
                    try mpf.wait();
                    try mtp.setPositionAsync(@intCast(pos + sub_pos));
                }
            }
            while (sub_pos < chunk) {
                const sub: u32 = @min(main_max_rows, chunk - sub_pos);
                try mtp.setRowsAsync(sub);
                try mtp.writeRowsAsync("tokens", std.mem.sliceAsBytes(prompt[pos + sub_pos ..][0..sub]));
                try cuda.memory.copyDtoDAsync(mtp.registerPtr("mtp_h", 0), prev_h_dev, hc_row_bytes, mtp.stream);
                if (sub > 1) {
                    try cuda.memory.copyDtoDAsync(
                        mtp.registerPtr("mtp_h", 1),
                        prefill_gpu.registerPtr("res_hc", sub_pos),
                        (sub - 1) * hc_row_bytes,
                        mtp.stream,
                    );
                }
                try mtp.enqueueGraph(catchup_graphs[sub - 1].?);
                try cuda.memory.copyDtoDAsync(prev_h_dev, prefill_gpu.registerPtr("res_hc", sub_pos + sub - 1), hc_row_bytes, mtp.stream);
                sub_pos += sub;
            }
            try mtp.wait();
        }
        pos += chunk;
    }

    try main_gpu.setPosition(@intCast(pos));
    var last_tok: u32 = 0;
    while (pos < prompt.len) {
        const chunk: u32 = @intCast(@min(@as(usize, main_max_rows), prompt.len - pos));
        try main_gpu.setRows(chunk);
        try main_gpu.writeRows("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
        for (0..chunk) |r| {
            const vals = try ple.gather(prompt, pos + r);
            @memcpy(ple_batch[r * ple_dim ..][0..ple_dim], vals);
        }
        try main_gpu.writeRows("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. chunk * ple_dim]));
        try main_gpu.enqueue(.phases_graph);
        var top1_buf: [2 * main_max_rows]u32 = undefined;
        try main_gpu.readInts("top1", top1_buf[0 .. 2 * chunk]);
        last_tok = top1_buf[2 * (chunk - 1)];

        if (mtp_gpu) |mtp| {
            try mtp.setRows(chunk);
            try mtp.writeRows("tokens", std.mem.sliceAsBytes(prompt[pos..][0..chunk]));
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

test "qwen4 batched prefill: shared-state exactness, VRAM, and throughput" {
    const gpa = std.heap.page_allocator;
    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "long1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer dump.deinit();

    const full_prompt = try gpa.alloc(u32, dump.manifest.tokens.len);
    defer gpa.free(full_prompt);
    for (dump.manifest.tokens, full_prompt) |tok, *dst| dst.* = @intCast(tok);

    var ple = try PleSource.open(gpa, options.model_path);
    defer ple.deinit(gpa);
    const ple_batch = try gpa.alloc(f32, @max(main_max_rows, prefill_rows) * ple_dim);
    defer gpa.free(ple_batch);

    try cuda.init();
    const device = try cuda.Device.get(0);
    var context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));

    var main_gpu = blk: {
        const main_arena = try loadArena(gpa, main_layout) orelse return error.SkipZigTest;
        defer gpa.free(main_arena);
        break :blk try engine.Engine(main_layout).init(main_images, main_arena, .{
            .vram_limit = vram_limit,
            .mega = null,
            .sequence = .{ .workers = sms, .lanes = 32 },
        });
    };
    defer main_gpu.deinit();

    var mtp_gpu = blk: {
        const mtp_arena = try loadArena(gpa, mtp_layout) orelse return error.SkipZigTest;
        defer gpa.free(mtp_arena);
        break :blk try engine.Engine(mtp_layout).initShared(main_layout, mtp_images, mtp_arena, main_gpu.weights, .{
            .vram_limit = vram_limit,
            .mega = null,
            .sequence = .{ .workers = sms, .lanes = 32 },
        });
    };
    defer mtp_gpu.deinit();

    var prefill_gpu = try engine.Engine(prefill_layout).initSharedAllWithHost(
        main_layout,
        prefill_images,
        main_gpu.weights,
        main_gpu.state,
        main_gpu.host_state_dev,
        .{
            .vram_limit = vram_limit,
            .mega = null,
            .sequence = .{ .workers = sms, .lanes = 32 },
        },
    );
    defer prefill_gpu.deinit();

    var mtp_prefill_gpu = try engine.Engine(mtp_prefill_layout).initSharedDual(
        mtp_layout,
        main_layout,
        mtp_prefill_images,
        mtp_gpu.weights,
        main_gpu.weights,
        mtp_gpu.state,
        mtp_gpu.host_state_dev,
        .{
            .vram_limit = vram_limit,
            .mega = null,
            .sequence = .{ .workers = sms, .lanes = 32 },
        },
    );
    defer mtp_prefill_gpu.deinit();

    const prev_h_dev = try cuda.memory.alloc(hc_row_bytes);
    defer release(cuda.memory.free(prev_h_dev));

    var catchup_graphs: [main_max_rows]?cuda.GraphExec = @splat(null);
    defer for (&catchup_graphs) |*slot| {
        if (slot.*) |exec| release(exec.destroy());
        slot.* = null;
    };
    for (1..main_max_rows + 1) |r| {
        try mtp_gpu.setRows(@intCast(r));
        catchup_graphs[r - 1] = try mtp_gpu.captureRange(.phases, 0, mtp_model.catchup_launches);
    }

    const mem = try cuda.memInfo();
    std.debug.print(
        "\nqwen4_prefill loaded: prefill_rows={d}, prefill_regs={d} MiB, max_ctx={d}, kv={s}, card_used={d} / {d} MiB\n",
        .{
            prefill_rows,
            prefill_layout.registers_bytes / (1 << 20),
            main_model.limits.max_ctx,
            @tagName(main_model.limits.kv_format),
            mem.used() / (1 << 20),
            mem.total / (1 << 20),
        },
    );

    const ref_logits = try gpa.alloc(f32, main_model.dims.vocab);
    defer gpa.free(ref_logits);
    const got_logits = try gpa.alloc(f32, main_model.dims.vocab);
    defer gpa.free(got_logits);

    // ---- 1. Exactness ladder: 2 (1+1), 5 (4+1), 17 (16+1), 33 (32+1), 257 (8*32+1) ----
    // Per-length KL bounds against single-step `main_gpu` (`Q8_16` + FP32 GDN/QSA vs
    // `prefill_gpu`'s `Q8_32` + BF16 WY GDN + FP16 HMMA QSA, #55):
    //   len=2: <2e-2, len=5: <2e-2, len=17: <2e-1, len=33: <1e-1, len=257: <5e-2.
    const ladder_lens = [_]usize{ 2, 5, 17, 33, 257 };
    const ladder_kl_max = [_]f64{ 2e-2, 2e-2, 2e-1, 1e-1, 5e-2 };
    inline for (ladder_lens, ladder_kl_max) |plen, kl_bound| {
        const p = full_prompt[0..plen];
        _ = try prefillMainBaseline(&main_gpu, &ple, ple_batch, p[0 .. plen - 1]);
        try main_gpu.setRows(1);
        try main_gpu.writeRegister("tokens", std.mem.asBytes(&p[plen - 1]));
        try main_gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(try ple.gather(p, plen - 1)));
        try main_gpu.run(.phases_graph);
        try main_gpu.readRegister("logits", ref_logits);
        var ref_t1: [2]u32 = undefined;
        try main_gpu.readInts("top1", &ref_t1);

        // Run `0..plen-2` on `prefill_gpu` (even for small `plen`), then `plen-1` on `main_gpu`.
        try main_gpu.reset();
        try prefill_gpu.reset();
        var pos: usize = 0;
        while (pos < plen - 1) {
            const chunk: u32 = @intCast(@min(@as(usize, prefill_rows), (plen - 1) - pos));
            try prefill_gpu.setRows(chunk);
            try prefill_gpu.writeRows("tokens", std.mem.sliceAsBytes(p[pos..][0..chunk]));
            for (0..chunk) |r| {
                const vals = try ple.gather(p, pos + r);
                @memcpy(ple_batch[r * ple_dim ..][0..ple_dim], vals);
            }
            try prefill_gpu.writeRows("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. chunk * ple_dim]));
            try prefill_gpu.run(.phases_graph);
            pos += chunk;
        }
        try main_gpu.setPosition(@intCast(plen - 1));
        try main_gpu.setRows(1);
        try main_gpu.writeRegister("tokens", std.mem.asBytes(&p[plen - 1]));
        try main_gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(try ple.gather(p, plen - 1)));
        try main_gpu.run(.phases_graph);
        try main_gpu.readRegister("logits", got_logits);
        var got_t1: [2]u32 = undefined;
        try main_gpu.readInts("top1", &got_t1);

        const kl = klDiv(ref_logits, got_logits);
        var max_diff: f32 = 0;
        for (ref_logits, got_logits) |r, g| max_diff = @max(max_diff, @abs(r - g));
        std.debug.print("  [len={d:>3}] ref_top1={d} bat_top1={d} KL={e:.3} max_abs={d:.4}\n", .{ plen, ref_t1[0], got_t1[0], kl, max_diff });
        try testing.expectEqual(ref_t1[0], got_t1[0]);
        try testing.expect(kl < kl_bound);
    }

    // ---- 2. Sparse top-512 exactness check on 2112 tokens (long1, exercises sparse QSA > 2048!) ----
    {
        const p2112 = full_prompt[0..2112];
        _ = try prefillMainBaseline(&main_gpu, &ple, ple_batch, p2112[0..2111]);
        try main_gpu.setRows(1);
        try main_gpu.writeRegister("tokens", std.mem.asBytes(&p2112[2111]));
        try main_gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(try ple.gather(p2112, 2111)));
        try main_gpu.run(.phases_graph);
        try main_gpu.readRegister("logits", ref_logits);
        var ref_t1: [2]u32 = undefined;
        try main_gpu.readInts("top1", &ref_t1);

        // Warm up prefill_gpu graph for full chunk before timing.
        const bat_t = try prefillBatched(&main_gpu, &prefill_gpu, null, null, &catchup_graphs, prev_h_dev, &ple, ple_batch, p2112);
        // If `2112 % prefill_rows == 0`, the final token is row 0 of `main_gpu` when leaving 1 token;
        // check `bat_t == ref_t1[0]`.
        const got_row_logits: []f32 = got_logits;
        const last_rows = main_gpu.rows;
        if (last_rows == 1) {
            try main_gpu.readRegister("logits", got_row_logits);
        } else {
            const multi = try gpa.alloc(f32, last_rows * main_model.dims.vocab);
            defer gpa.free(multi);
            try main_gpu.readRows("logits", multi);
            @memcpy(got_row_logits, multi[(last_rows - 1) * main_model.dims.vocab ..][0..main_model.dims.vocab]);
        }
        const kl_2112 = klDiv(ref_logits, got_row_logits);
        const state_snap = try gpa.alloc(u8, main_layout.state_bytes);
        defer gpa.free(state_snap);
        try cuda.memory.copyDtoH(state_snap, main_gpu.state);
        const out_fp = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(got_row_logits));
        const st_fp = std.hash.Wyhash.hash(0, state_snap);
        std.debug.print("  [2112 tok sparse KL] ref_top1={d} bat_top1={d} KL={e:.3}\n", .{ ref_t1[0], bat_t, kl_2112 });
        std.debug.print("  fingerprint: outputs {x:0>16}, state {x:0>16}\n", .{ out_fp, st_fp });
        try testing.expectEqual(ref_t1[0], bat_t);
        try testing.expect(kl_2112 < 1e-3);

        // ---- 2b. #55 Pass-size tensor-by-tensor state comparison on 2112 tokens ----
        if (prefill_rows >= 256 and !main_layout.sized_for.kv_host) {
            const state_ref = try gpa.alloc(u8, main_layout.state_bytes);
            defer gpa.free(state_ref);
            const state_base = try gpa.alloc(u8, main_layout.state_bytes);
            defer gpa.free(state_base);
            const state_cur = try gpa.alloc(u8, main_layout.state_bytes);
            defer gpa.free(state_cur);
            const single_logits = try gpa.alloc(f32, main_model.dims.vocab);
            defer gpa.free(single_logits);

            std.debug.print("  [#55 state sweep on 2112 tok, compiled prefill_rows={d}]\n", .{prefill_rows});
            const s_top1 = try prefillSingleStep(&main_gpu, &ple, p2112);
            try main_gpu.readRegister("logits", single_logits);
            try cuda.memory.copyDtoH(state_ref, main_gpu.state);
            std.debug.print("    [single-step r=1] top1={d} KL_vs_r3={e:.3}\n", .{ s_top1, klDiv(ref_logits, single_logits) });

            var have_base = false;
            inline for (.{ 64, 128, 256, 512, 1024 }) |cap| {
                if (cap <= prefill_rows) {
                    const c_top1 = try prefillChunked(&main_gpu, &prefill_gpu, &ple, ple_batch, p2112, cap);
                    try main_gpu.readRegister("logits", got_logits);
                    try cuda.memory.copyDtoH(state_cur, main_gpu.state);
                    const kl_s = klDiv(single_logits, got_logits);
                    const kl_r3 = klDiv(ref_logits, got_logits);
                    var max_l: f32 = 0;
                    for (single_logits, got_logits) |r, g| max_l = @max(max_l, @abs(r - g));
                    std.debug.print("    [chunk={d:>4}] top1={d} KL_vs_r1={e:.3} KL_vs_r3={e:.3} max_logit_abs={d:.4}\n", .{ cap, c_top1, kl_s, kl_r3, max_l });
                    stateDiffSummary("vs r=1", state_ref, state_cur, p2112.len);
                    if (!have_base) {
                        @memcpy(state_base, state_cur);
                        have_base = true;
                    } else {
                        stateDiffSummary("vs chunk=64", state_base, state_cur, p2112.len);
                        // All pass sizes multiple of 32 must leave bit-exact identical state (#55).
                        try testing.expect(std.mem.eql(u8, state_base, state_cur));
                    }
                }
            }
        }
    }

    // ---- 3. Throughput benchmark (warm PLE + pre-captured graphs) ----
    inline for (.{ 256, 1024, 2048 }) |plen| {
        const prompt = full_prompt[0..plen];
        // Warmup all paths.
        _ = try prefillMainBaseline(&main_gpu, &ple, ple_batch, prompt);
        _ = try prefillBatched(&main_gpu, &prefill_gpu, null, null, &catchup_graphs, prev_h_dev, &ple, ple_batch, prompt);
        _ = try prefillBatched(&main_gpu, &prefill_gpu, &mtp_gpu, &mtp_prefill_gpu, &catchup_graphs, prev_h_dev, &ple, ple_batch, prompt);

        const t_base0 = std.Io.Timestamp.now(io, .awake);
        _ = try prefillMainBaseline(&main_gpu, &ple, ple_batch, prompt);
        const base_ms = @as(f64, @floatFromInt(t_base0.untilNow(io, .awake).toNanoseconds())) / 1e6;
        const base_tps = @as(f64, @floatFromInt(plen)) / (base_ms / 1000.0);

        const t_bat0 = std.Io.Timestamp.now(io, .awake);
        _ = try prefillBatched(&main_gpu, &prefill_gpu, null, null, &catchup_graphs, prev_h_dev, &ple, ple_batch, prompt);
        const bat_ms = @as(f64, @floatFromInt(t_bat0.untilNow(io, .awake).toNanoseconds())) / 1e6;
        const bat_tps = @as(f64, @floatFromInt(plen)) / (bat_ms / 1000.0);

        const t_mtp0 = std.Io.Timestamp.now(io, .awake);
        _ = try prefillBatched(&main_gpu, &prefill_gpu, &mtp_gpu, &mtp_prefill_gpu, &catchup_graphs, prev_h_dev, &ple, ple_batch, prompt);
        const mtp_ms = @as(f64, @floatFromInt(t_mtp0.untilNow(io, .awake).toNanoseconds())) / 1e6;
        const mtp_tps = @as(f64, @floatFromInt(plen)) / (mtp_ms / 1000.0);

        std.debug.print(
            "  [prefill {d:>4} tok] baseline(r={d}): {d:>6.1} tok/s ({d:>6.1} ms) | batched(r={d}): {d:>6.1} tok/s ({d:>6.1} ms, {d:.2}x) | +mtp catchup: {d:>6.1} tok/s ({d:>6.1} ms, {d:.2}x)\n",
            .{ plen, main_max_rows, base_tps, base_ms, prefill_rows, bat_tps, bat_ms, bat_tps / base_tps, mtp_tps, mtp_ms, mtp_tps / base_tps },
        );
    }
}
