//! Captures exact MoE router selections (`moe_topk[token][40][8]`) across 2048
//! real tokens of `long1` into `zig-out/bench/qwen4_moe_trace_2048.bin` for
//! offline cache policy & elastic VRAM simulation (`#22`, `tools/moe_cache_sim.py`).

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const validate = @import("validate");
const models = @import("models");
const options = @import("ref_options");

const main_model = models.qwen4_35b_a3b;
const main_layout = main_model.layout;
const main_images = @import("main_images").images;

const testing = std.testing;
const io = testing.io;
const vram_limit: u64 = 22 << 30;
const dims = main_model.dims;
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

test "capture qwen4 2048-token MoE routing trace" {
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

    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "long1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer dump.deinit();

    const n_tokens: usize = @min(@as(usize, 2048), (dump.manifest.tokens.len / rows) * rows);
    const tokens = try gpa.alloc(u32, n_tokens);
    defer gpa.free(tokens);
    for (0..n_tokens) |i| tokens[i] = @intCast(dump.manifest.tokens[i]);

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

    try gpu.reset();
    try gpu.setRows(rows);

    const ple_batch = try gpa.alloc(f32, rows * ple_dim);
    defer gpa.free(ple_batch);

    // Output layout: `[n_tokens][40][8]u32`.
    const trace = try gpa.alloc(u32, n_tokens * main_model.n_layer * dims.top_k);
    defer gpa.free(trace);
    const pass_buf = try gpa.alloc(u32, main_model.n_layer * rows * dims.top_k);
    defer gpa.free(pass_buf);

    const moe_topk_ptr = gpu.registerPtr("moe_topk", 0);
    const layer_bytes = rows * dims.top_k * @sizeOf(u32);

    const t0 = std.Io.Timestamp.now(io, .awake);
    var pos: usize = 0;
    while (pos < n_tokens) : (pos += rows) {
        for (0..rows) |r| {
            const pv = try ple.gather(tokens, pos + r);
            @memcpy(ple_batch[r * ple_dim ..][0..ple_dim], pv);
        }
        try gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(tokens[pos..][0..rows]));
        try gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_batch));

        var prev: usize = 0;
        for (router_indices, 0..) |r_idx, layer| {
            const count = r_idx - prev + 1;
            try gpu.enqueuePart(.phases, prev, count);
            const dst = std.mem.sliceAsBytes(pass_buf[layer * rows * dims.top_k ..][0 .. rows * dims.top_k]);
            try cuda.memory.copyDtoHAsync(dst, moe_topk_ptr, gpu.stream);
            _ = layer_bytes;
            prev = r_idx + 1;
        }
        if (prev < total_launches) {
            try gpu.enqueuePart(.phases, prev, total_launches - prev);
        }
        try gpu.wait();
        // `enqueuePart` does not update host `gpu.pos`; keep device `Step.pos` synced cleanly
        // (the `advance` phase inside `.phases` already bumped device `Step.pos` by `rows`).

        // Transpose `[layer][r][top_k]` -> `[pos + r][layer][top_k]`.
        for (0..rows) |r| {
            for (0..main_model.n_layer) |layer| {
                const src = pass_buf[(layer * rows + r) * dims.top_k ..][0..dims.top_k];
                const dst = trace[((pos + r) * main_model.n_layer + layer) * dims.top_k ..][0..dims.top_k];
                @memcpy(dst, src);
            }
        }
    }
    const elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;

    // Write binary trace to `zig-out/bench/qwen4_moe_trace_2048.bin`.
    try std.Io.Dir.cwd().createDirPath(io, "zig-out/bench");
    const out_file = try std.Io.Dir.cwd().createFile(io, "zig-out/bench/qwen4_moe_trace_2048.bin", .{});
    defer out_file.close(io);
    try out_file.writePositionalAll(io, std.mem.sliceAsBytes(trace), 0);

    std.debug.print(
        "\nCaptured Qwen4 MoE routing trace: {d} tokens x {d} layers x top-{d} ({d} KiB) in {d:.1} ms -> zig-out/bench/qwen4_moe_trace_2048.bin\n",
        .{ n_tokens, main_model.n_layer, dims.top_k, (trace.len * @sizeOf(u32)) >> 10, elapsed_ms },
    );
}
