//! Captures exact MoE input activations (`cur[token][40][2048]` f16) and router
//! top-8 selections (`moe_topk[token][40][8]` u32) across 2048 strictly disjoint
//! calibration tokens (zero overlap with `p1` / `long1` eval!) for offline
//! Ampere-native `E8P` Block-LDLQ quantization (`Acte XXIV`).

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const models = @import("models");
const options = @import("ref_options");

const main_model = models.qwen4_35b_a3b;
const main_layout = main_model.layout;
const main_images = @import("main_images").images;

const testing = std.testing;
const io = testing.io;
const vram_limit: u64 = 22 << 30;
const dims = main_model.dims;
const width = dims.d_model;
const ple_dim = dims.ple_dim;

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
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

fn readWholeFile(gpa: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const stat = try f.stat(io);
    const sz: usize = @min(@as(usize, @intCast(stat.size)), max_bytes);
    const buf = try gpa.alloc(u8, sz);
    errdefer gpa.free(buf);
    var filled: usize = 0;
    while (filled < sz) {
        const n = try f.readPositionalAll(io, buf[filled..], filled);
        if (n == 0) break;
        filled += n;
    }
    return buf;
}

test "capture qwen4 2048-token disjoint MoE calibration activations and routing" {
    const gpa = testing.allocator;
    const rows: u32 = main_model.limits.max_rows;

    const router_indices: [main_model.n_layer]usize = comptime blk: {
        @setEvalBranchQuota(10_000_000);
        const launches = main_layout.launches(.phases);
        var out: [main_model.n_layer]usize = undefined;
        var found: usize = 0;
        for (launches, 0..) |launch, idx| {
            const info = main_layout.kernel_info[launch.kernel];
            if (std.mem.eql(u8, info.phase, "ffn_moe_router")) {
                out[found] = idx;
                found += 1;
            }
        }
        std.debug.assert(found == main_model.n_layer);
        break :blk out;
    };
    const total_launches = comptime main_layout.launches(.phases).len;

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

    var tok = try tokenizer.Tokenizer.fromGguf(gpa, &header);
    defer tok.deinit();

    // 16 strictly disjoint multilingual calibration sources (4 EN + 4 Code + 4 FR + 4 Math/Sci/JSON/Net = 8,192 tokens).
    const cal_sources = [_][]const u8{
        "zig-out/bench/qwen4_cal_seqs/seq_00.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_01.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_02.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_03.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_04.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_05.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_06.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_07.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_08.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_09.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_10.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_11.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_12.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_13.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_14.txt",
        "zig-out/bench/qwen4_cal_seqs/seq_15.txt",
    };
    const toks_per_seq: usize = 512;
    const n_seqs: usize = cal_sources.len;
    const total_tokens: usize = toks_per_seq * n_seqs;
    const seq_tokens = try gpa.alloc(u32, total_tokens);
    defer gpa.free(seq_tokens);

    for (cal_sources, 0..) |src_path, si| {
        const text = try readWholeFile(gpa, src_path, 64 * 1024);
        defer gpa.free(text);
        const ids = try tok.encode(gpa, text, false);
        defer gpa.free(ids);
        if (ids.len < toks_per_seq) return error.CalibrationSourceTooShort;
        @memcpy(seq_tokens[si * toks_per_seq ..][0..toks_per_seq], ids[0..toks_per_seq]);
    }

    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), main_layout.weights_bytes);
    defer gpa.free(arena);
    @memset(arena, 0);
    {
        const file = try std.Io.Dir.cwd().openFile(io, options.model_path, .{});
        defer file.close(io);
        const scratch = try gpa.alloc(u8, 4 << 20);
        defer gpa.free(scratch);
        try weights.arena.readFromHeader(io, file, &header, main_layout.placements, arena, scratch);
    }

    var ple = try PleSource.open(gpa, &header);
    defer ple.deinit(gpa);

    var gpu = try engine.Engine(main_layout).init(main_images, arena, .{
        .vram_limit = vram_limit,
        .mega = null,
        .sequence = .{ .workers = sms, .lanes = 32 },
    });
    defer gpu.deinit();

    const ple_batch = try gpa.alloc(f32, rows * ple_dim);
    defer gpa.free(ple_batch);

    // Output buffers:
    //   x_out:    `[40][total_tokens][2048]` f16 (layer-major so Python streams 1 layer = 8 MiB!)
    //   topk_out: `[40][total_tokens][8]` u32
    const x_out = try gpa.alloc(f16, main_model.n_layer * total_tokens * width);
    defer gpa.free(x_out);
    const topk_out = try gpa.alloc(u32, main_model.n_layer * total_tokens * dims.top_k);
    defer gpa.free(topk_out);

    const pass_cur = try gpa.alloc(f32, main_model.n_layer * rows * width);
    defer gpa.free(pass_cur);
    const pass_topk = try gpa.alloc(u32, main_model.n_layer * rows * dims.top_k);
    defer gpa.free(pass_topk);

    const cur_ptr = gpu.registerPtr("cur", 0);
    const moe_topk_ptr = gpu.registerPtr("moe_topk", 0);

    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..n_seqs) |si| {
        try gpu.reset();
        try gpu.setRows(rows);
        const ids = seq_tokens[si * toks_per_seq ..][0..toks_per_seq];
        var pos: usize = 0;
        while (pos < toks_per_seq) : (pos += rows) {
            for (0..rows) |r| {
                const pv = try ple.gather(ids, pos + r);
                @memcpy(ple_batch[r * ple_dim ..][0..ple_dim], pv);
            }
            try gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(ids[pos..][0..rows]));
            try gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_batch));

            var prev: usize = 0;
            for (router_indices, 0..) |r_idx, layer| {
                const count = r_idx - prev + 1;
                try gpu.enqueuePart(.phases, prev, count);
                const dst_x = std.mem.sliceAsBytes(pass_cur[layer * rows * width ..][0 .. rows * width]);
                const dst_k = std.mem.sliceAsBytes(pass_topk[layer * rows * dims.top_k ..][0 .. rows * dims.top_k]);
                try cuda.memory.copyDtoHAsync(dst_x, cur_ptr, gpu.stream);
                try cuda.memory.copyDtoHAsync(dst_k, moe_topk_ptr, gpu.stream);
                prev = r_idx + 1;
            }
            if (prev < total_launches) {
                try gpu.enqueuePart(.phases, prev, total_launches - prev);
            }
            try gpu.wait();

            for (0..main_model.n_layer) |layer| {
                for (0..rows) |r| {
                    const g_tok = si * toks_per_seq + pos + r;
                    const src_x = pass_cur[(layer * rows + r) * width ..][0..width];
                    const dst_x = x_out[(layer * total_tokens + g_tok) * width ..][0..width];
                    for (0..width) |c| dst_x[c] = @floatCast(src_x[c]);

                    const src_k = pass_topk[(layer * rows + r) * dims.top_k ..][0..dims.top_k];
                    const dst_k = topk_out[(layer * total_tokens + g_tok) * dims.top_k ..][0..dims.top_k];
                    @memcpy(dst_k, src_k);
                }
            }
        }
    }
    const elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;

    try std.Io.Dir.cwd().createDirPath(io, "zig-out/bench");
    {
        const fx = try std.Io.Dir.cwd().createFile(io, "zig-out/bench/qwen4_moe_cal_x.f16", .{});
        defer fx.close(io);
        try fx.writePositionalAll(io, std.mem.sliceAsBytes(x_out), 0);
    }
    {
        const fk = try std.Io.Dir.cwd().createFile(io, "zig-out/bench/qwen4_moe_cal_topk.u32", .{});
        defer fk.close(io);
        try fk.writePositionalAll(io, std.mem.sliceAsBytes(topk_out), 0);
    }

    std.debug.print(
        "\nCaptured Qwen4 disjoint MoE calibration: {d} tokens x {d} layers ({d} MiB f16 + {d} KiB topk) in {d:.1} ms\n",
        .{
            total_tokens,
            main_model.n_layer,
            (x_out.len * @sizeOf(f16)) >> 20,
            (topk_out.len * @sizeOf(u32)) >> 10,
            elapsed_ms,
        },
    );
}
