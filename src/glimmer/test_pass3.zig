//! Pass 3 clean profiling & A/B benchmark harness for **Muse-Glimmer-1.5-30B + DFlash-2** (`#157`).
//!
//! Runs a tight ~15 s GPU workload ideal for `nsys profile` and before/after A/B verdicts:
//! 1. `W=1` greedy decode (32 steady-state steps)
//! 2. `verify W=8` and `verify W=16` `forwardBlock` with 5 DFlash-2 taps (16 steps each)
//! 3. `DFlash-2` `W=16` end-to-end generation on Code (96 tok) & Math Reasoning (96 tok)
//! 4. `Prefill` on `256` / `1024` / `2048` tokens (`chunk=256` and `chunk=512`)

const std = @import("std");
const cuda = @import("cuda");
const glimmer = @import("glimmer");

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

const vram_limit_mib: u64 = 22_000;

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

test "Muse-Glimmer Pass 3 focused benchmark & nsys profile workload (#157)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var out_buf: [4096]u8 = undefined;
    var out_w = std.Io.File.stderr().writer(io, &out_buf);
    const out = &out_w.interface;

    if (!fileExists(io, default_gguf_path) or !fileExists(io, default_dflash_path)) {
        return error.SkipZigTest;
    }

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.scoped(.glimmer).warn("ctx destroy: {t}", .{err});

    var tok = try glimmer.GlimmerTokenizer.loadFromGgufPath(gpa, io, default_gguf_path);
    defer tok.deinit(gpa);

    var adapter = try glimmer.ServeAdapter.init(gpa, io, default_gguf_path, .{
        .max_ctx = 65_536,
        .initial_kv_cap = 65_536,
        .kv_mode = .sealkv_q4_1,
        .host_token_embd = true,
        .max_batch_rows = 512,
        .vram_ceiling_bytes = vram_limit_mib * (1 << 20),
    }, default_dflash_path, null);
    defer adapter.deinit();

    const vram_loaded = try queryUsedVramMiB();
    try out.print("\n[pass3] Loaded Muse-Glimmer + DFlash-2 | VRAM={d} MiB\n", .{vram_loaded});
    try out.flush();
    try std.testing.expect(vram_loaded <= vram_limit_mib);

    const code_msgs = [_]glimmer.chat.ChatMessage{
        .{ .role = "system", .content = "You are an expert systems programmer. Output clean code." },
        .{ .role = "user", .content = "Write an idiomatic iterative quicksort in Zig over []i32 with an explicit stack and a unit test." },
    };
    const math_msgs = [_]glimmer.chat.ChatMessage{
        .{ .role = "system", .content = "Solve step by step." },
        .{ .role = "user", .content = "Prove by induction that the sum of the first n odd positive integers equals n^2, then verify for n=5." },
    };

    const p_code = try glimmer.chat.encodeChat(&tok, gpa, &code_msgs, .{ .reasoning_effort = .off, .add_generation_prompt = true });
    defer gpa.free(p_code);
    const p_math = try glimmer.chat.encodeChat(&tok, gpa, &math_msgs, .{ .reasoning_effort = .medium, .add_generation_prompt = true });
    defer gpa.free(p_math);

    const eng = &adapter.eng;

    // 1. W=1 steady state (32 steps)
    {
        eng.reset();
        var pos: u32 = 0;
        var tok_cur: u32 = p_code[0];
        for (0..4) |_| {
            tok_cur = (try eng.forwardDecode(tok_cur, pos, null)).next_token;
            pos += 1;
        }
        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        for (0..32) |_| {
            tok_cur = (try eng.forwardDecode(tok_cur, pos, null)).next_token;
            pos += 1;
        }
        const dt_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1.0e6;
        const ms_tok = dt_ms / 32.0;
        try out.print("  [W=1 decode]      {d:5.2} ms/tok | {d:6.2} tok/s | {d:4.1}% HBM (16.3 ms floor)\n", .{
            ms_tok, 1000.0 / ms_tok, 16.3 * 100.0 / ms_tok,
        });
    }

    // 2. verify W=8 and W=16 steady state (16 steps)
    inline for ([_]u32{ 8, 16 }) |w| {
        eng.reset();
        var blk_toks: [16]u32 = undefined;
        for (0..w) |i| blk_toks[i] = p_code[i % p_code.len];
        _ = try eng.forwardBlock(blk_toks[0..w], 0, adapter.dflash.?.taps_dev);
        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        for (0..16) |s| {
            _ = try eng.forwardBlock(blk_toks[0..w], @intCast((s + 1) * w), adapter.dflash.?.taps_dev);
        }
        const dt_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1.0e6;
        const ms_step = dt_ms / 16.0;
        try out.print("  [verify W={d: >2}]     {d:5.2} ms/step | eff_bw={d:5.1} GB/s ({d:4.1}% HBM)\n", .{
            w, ms_step, 15.28 * 1000.0 / ms_step, 16.3 * 100.0 / ms_step,
        });
    }

    // 3. DFlash-2 W=8, W=16, and Adaptive W∈{8,16} end-to-end on Code & Math Reasoning (96 tok)
    for ([_]struct { label: []const u8, ids: []const u32 }{
        .{ .label = "code", .ids = p_code },
        .{ .label = "math", .ids = p_math },
    }) |tc| {
        for ([_]struct { tag: []const u8, w: u32, adapt: bool }{
            .{ .tag = "W=8 ", .w = 8, .adapt = false },
            .{ .tag = "W=16", .w = 16, .adapt = false },
            .{ .tag = "Adpt", .w = 16, .adapt = true },
        }) |mode| {
            adapter.resetCache();
            var col: TokenCollector = .{ .gpa = gpa };
            defer col.deinit();
            const res = try adapter.generate(tc.ids, .{
                .max_tokens = 96,
                .special = tok.special,
                .is_greedy = true,
                .starts_in_user_channel = true,
                .use_dflash = true,
                .max_draft_width = mode.w,
                .adaptive_draft_width = mode.adapt,
            }, col.asSink());
            const rds: f64 = @floatFromInt(@max(res.dflash_rounds, 1));
            const tok_rd: f64 = @as(f64, @floatFromInt(res.dflash_accepted + res.dflash_rounds)) / rds;
            try out.print(
                "  [DFlash {s} {s: <4}] acc={d:3}/{d:3} ({d:.2} tok/rd) | dec={d:6.2} tok/s | draft={d:4.1}ms ver={d:4.1}ms ing={d:3.1}ms\n",
                .{ mode.tag, tc.label, res.dflash_accepted, res.dflash_drafted, tok_rd, res.tok_per_sec, res.dflash_draft_ms / rds, res.dflash_verify_ms / rds, res.dflash_ingest_ms / rds },
            );
        }
    }

    // 4. Prefill 256 / 1024 / 2048 tokens (chunk=512)
    const long_toks = try gpa.alloc(u32, 2048);
    defer gpa.free(long_toks);
    for (long_toks, 0..) |*dst, i| dst.* = p_code[i % p_code.len];

    for ([_]u32{ 256, 1024, 2048 }) |plen| {
        eng.reset();
        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        var cur: u32 = 0;
        while (cur < plen) {
            const take: u32 = @min(@as(u32, 512), plen - cur);
            _ = try eng.prefillChunk(long_toks[cur .. cur + take], cur, cur + take == plen, null);
            cur += take;
        }
        const dt_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1.0e6;
        try out.print("  [prefill {d:4} tok] {d:6.1} ms | {d:7.1} tok/s\n", .{
            plen, dt_ms, @as(f64, @floatFromInt(plen)) * 1000.0 / dt_ms,
        });
    }
    try out.flush();
}
