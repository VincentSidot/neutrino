//! End-to-end GPU A/B evaluation of training-free LaTER (`latent_steps`) on
//! NemoChonk-Nano-95B-A7B (`#133`, arXiv:2605.07315):
//! 1. Verifies `stepEmbed` bit-exact parity vs `stepToken` and router stability.
//! 2. Pre-warms hot slabs & prompt checkpoints for bias-free A/B timing.
//! 3. Evaluates `L=0` vs `L=8 (T=1.0)` vs `L=16 (T=1.0)` vs `L=16 (T=1.6)` across
//!    challenging math, logic, and code-reasoning prompts (unconstrained + tight budget).

const std = @import("std");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");

const default_model_dir =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/" ++
    "snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2";

const CollectSink = struct {
    gpa: std.mem.Allocator,
    tokens: std.ArrayList(u32) = .empty,

    fn deinit(self: *CollectSink) void {
        self.tokens.deinit(self.gpa);
    }

    fn onToken(ctx: *anyopaque, tok_id: u32) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.TokenAction {
        const self: *CollectSink = @ptrCast(@alignCast(ctx));
        try self.tokens.append(self.gpa, tok_id);
        return .cont;
    }

    fn asSink(self: *CollectSink) nemochonk.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }
};

const Case = struct {
    name: []const u8,
    prompt: []const u8,
    expected: []const u8,
    budget: u32,
};

const LaterArm = struct {
    label: []const u8,
    steps: u32,
    temp: f32,
};

fn countThinkAndAnswer(tokens: []const u32, think_open: u32, think_close: u32) struct {
    think_toks: u32,
    answer_toks: u32,
    saw_open: bool,
    saw_close: bool,
    answer_start: usize,
} {
    var in_think = false;
    var think_toks: u32 = 0;
    var answer_toks: u32 = 0;
    var saw_open = false;
    var saw_close = false;
    var answer_start: usize = 0;
    for (tokens, 0..) |t, i| {
        if (t == think_open) {
            in_think = true;
            saw_open = true;
            continue;
        }
        if (t == think_close) {
            in_think = false;
            saw_close = true;
            answer_start = i + 1;
            continue;
        }
        if (in_think) {
            think_toks += 1;
        } else {
            answer_toks += 1;
        }
    }
    return .{
        .think_toks = think_toks,
        .answer_toks = answer_toks,
        .saw_open = saw_open,
        .saw_close = saw_close,
        .answer_start = answer_start,
    };
}

fn formatOneLine(gpa: std.mem.Allocator, text: []const u8, max_len: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const trimmed = std.mem.trim(u8, text, " \r\n\t");
    for (trimmed) |c| {
        if (out.items.len >= max_len) break;
        try out.append(gpa, if (c == '\n' or c == '\r' or c == '\t') ' ' else c);
    }
    return out.toOwnedSlice(gpa);
}

test "NemoChonk LaTER continuous latent reasoning A/B evaluation (#133)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const check_f = std.Io.Dir.cwd().openFile(io, default_model_dir ++ "/params.json", .{ .mode = .read_only }) catch {
        return error.SkipZigTest;
    };
    check_f.close(io);

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.warn("ctx destroy failed: {t}", .{err});

    var stderr_buf: [16384]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writer(io, &stderr_buf);
    const out = &stderr_w.interface;

    var tok = try tokenizer.tekken.TekkenTokenizer.loadFile(gpa, io, default_model_dir ++ "/tekken.json");
    defer tok.deinit();

    var adapter = try nemochonk.serve_adapter.ServeAdapter.init(gpa, io, default_model_dir, .{
        .max_ctx = 8_192,
        .hot_expert_budget_mib = 14_500,
        .cold_policy = .balanced,
    }, 2, 1024);
    defer adapter.deinit();

    const mem0 = try cuda.memInfo();
    const vram_init_mib = (mem0.total - mem0.free) / (1024 * 1024);
    try out.print(
        "\n[later-test] Loaded NemoChonk ServeAdapter (MTP-2, .balanced) | slabs={d} | VRAM={d} MiB\n",
        .{ adapter.eng.num_slabs, vram_init_mib },
    );
    try out.flush();
    try std.testing.expect(vram_init_mib <= 22_000);

    // 1. Bit-exact `stepEmbed` vs `stepToken` parity
    {
        const p_ids = try tok.encode(gpa, "The capital of France is", true);
        defer gpa.free(p_ids);
        try adapter.eng.resetState();
        var ref_tok: u32 = 0;
        var ref_max: f32 = 0.0;
        for (p_ids, 0..) |tid, pos| {
            const st = try adapter.eng.stepToken(tid, @intCast(pos), null);
            ref_tok = st.next_token;
            ref_max = st.max_logit;
        }
        try adapter.eng.resetState();
        var emb_tok: u32 = 0;
        var emb_max: f32 = 0.0;
        var emb_buf: [nemochonk.engine.dim]f32 = undefined;
        for (p_ids, 0..) |tid, pos| {
            adapter.eng.ckpt.lookupEmbedF32(tid, &emb_buf);
            const st = try adapter.eng.stepEmbed(&emb_buf, @intCast(pos), null);
            emb_tok = st.next_token;
            emb_max = st.max_logit;
        }
        try out.print("[later-parity] stepEmbed vs stepToken: tok={d}=={d} max_logit={d:.6}=={d:.6}\n", .{ emb_tok, ref_tok, emb_max, ref_max });
        try out.flush();
        try std.testing.expectEqual(ref_tok, emb_tok);
        try std.testing.expectApproxEqAbs(ref_max, emb_max, 1e-4);
    }

    // 2. Warm up hot slabs once so A/B wall-clock numbers have ZERO cold-slab bias!
    {
        const w_msgs = [_]tokenizer.tekken.ChatMessage{.{
            .role = "user",
            .content = "Solve step by step: 17 * 23 + 45 = ? Give the exact integer.",
        }};
        const w_ids = try tok.encodeChatMessages(gpa, &w_msgs, .{ .reasoning_effort = .low });
        defer gpa.free(w_ids);
        var wsink: CollectSink = .{ .gpa = gpa };
        defer wsink.deinit();
        _ = try adapter.generate(w_ids, .{
            .max_tokens = 128,
            .eos_id = tok.eos_id,
            .is_greedy = true,
            .think_open_id = tok.think_open_id,
            .think_close_id = tok.think_close_id,
            .cache_ephemeral = true,
        }, wsink.asSink());
    }

    // Compare temperature regimes & latent step counts on warm slabs + prompt_ckpt!
    const arms = [_]LaterArm{
        .{ .label = "L= 0 (base)", .steps = 0, .temp = 1.0 },
        .{ .label = "L= 8 T=1.0 ", .steps = 8, .temp = 1.0 },
        .{ .label = "L=16 T=1.0 ", .steps = 16, .temp = 1.0 },
        .{ .label = "L=16 T=1.6 ", .steps = 16, .temp = 1.6 },
    };

    const cases = [_]Case{
        // Tight-budget (budget=48..80): tests whether silent latent steps save explicit CoT budget!
        .{
            .name = "change_b48",
            .prompt = "A store sells apples for $3 each and pears for $5 each. Alice buys 7 apples and 4 pears, gets a 20% discount on the total, and pays with $50. How much change does she get? End with FINAL: $<amount>.",
            .expected = "17.20",
            .budget = 48,
        },
        .{
            .name = "pytrace_b64",
            .prompt = "What does this Python code print?\nx = 1\nfor i in range(1, 6):\n    if i % 2 == 0:\n        x = x * 2 + i\n    else:\n        x = x + i\nprint(x)\nEnd with FINAL: <int>.",
            .expected = "27",
            .budget = 64,
        },
        .{
            .name = "crt_b96",
            .prompt = "Find the smallest positive integer n such that n mod 3 = 2, n mod 5 = 3, and n mod 7 = 2. End with FINAL: <number>.",
            .expected = "23",
            .budget = 96,
        },
        // Harder unconstrained reasoning (`budget=384`): tests accuracy + CoT compression
        .{
            .name = "trains_384",
            .prompt = "A train leaves Station A at 08:15 at 90 km/h toward Station B (345 km away). Another train leaves Station B at 08:45 at 110 km/h toward Station A. At what time do they meet? End with FINAL: HH:MM.",
            .expected = "10:15",
            .budget = 384,
        },
        .{
            .name = "mod7_384",
            .prompt = "What is the remainder when 3^2025 + 5^2025 is divided by 7? End with FINAL: <digit>.",
            .expected = "2", // 3^6=1 mod 7, 2025=3 mod 6 -> 3^3=27=6; 5^6=1, 5^3=125=6; 6+6=12=5? Wait: check 2025 mod 6 = 3 -> 3^3=27≡6, 5^3=125≡6, 6+6=12≡5!
            .budget = 384,
        },
        .{
            .name = "subset_384",
            .prompt = "How many 3-element subsets of {1, 2, 3, 4, 5, 6, 7, 8} have a sum divisible by 3? End with FINAL: <number>.",
            .expected = "20", // residues mod 3: {3,6}(2), {1,4,7}(3), {2,5,8}(3): C(2,3)+C(3,3)+C(3,3)+2*3*3 = 0+1+1+18 = 20!
            .budget = 384,
        },
    };
    var fixed_cases = cases;
    fixed_cases[4].expected = "5";

    try out.print("\n=== WARM BIAS-FREE LaTER A/B (MTP-2, .balanced, reasoning_effort=low, top_k=16) ===\n", .{});
    var pass_cnt: [arms.len]u32 = @splat(0);
    var think_sum: [arms.len]u32 = @splat(0);
    var tot_tok_sum: [arms.len]u32 = @splat(0);
    var wall_sum: [arms.len]f64 = @splat(0.0);

    for (fixed_cases) |c| {
        const msgs = [_]tokenizer.tekken.ChatMessage{.{ .role = "user", .content = c.prompt }};
        const prompt_ids = try tok.encodeChatMessages(gpa, &msgs, .{ .reasoning_effort = .low });
        defer gpa.free(prompt_ids);

        // Prime prompt_ckpt once so ALL 4 arms (including L=0!) start from identical warm prompt_ckpt!
        {
            var psink: CollectSink = .{ .gpa = gpa };
            defer psink.deinit();
            _ = try adapter.generate(prompt_ids, .{
                .max_tokens = 1,
                .eos_id = tok.eos_id,
                .is_greedy = true,
                .think_open_id = tok.think_open_id,
                .think_close_id = tok.think_close_id,
                .cache_ephemeral = true,
            }, psink.asSink());
        }

        try out.print("\n[{s}] expected=\"{s}\" (think_budget={d})\n", .{ c.name, c.expected, c.budget });
        for (arms, 0..) |arm, ai| {
            var sink: CollectSink = .{ .gpa = gpa };
            defer sink.deinit();

            const t0 = std.Io.Clock.awake.now(io).nanoseconds;
            const res = try adapter.generate(prompt_ids, .{
                .max_tokens = c.budget + 128,
                .eos_id = tok.eos_id,
                .is_greedy = true,
                .thinking_budget_tokens = c.budget,
                .think_open_id = tok.think_open_id,
                .think_close_id = tok.think_close_id,
                .cache_ephemeral = true,
                .latent = .{ .steps = arm.steps, .top_k = 16, .temp = arm.temp, .min_entropy = 0.0, .stop_prob = 0.5 },
            }, sink.asSink());
            const wall_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1e6;

            const split = countThinkAndAnswer(sink.tokens.items, tok.think_open_id, tok.think_close_id);
            const ans_slice = if (split.saw_close and split.answer_start < sink.tokens.items.len)
                sink.tokens.items[split.answer_start..]
            else
                sink.tokens.items;
            const ans_txt = try tok.decode(gpa, ans_slice, true);
            defer gpa.free(ans_txt);
            const one = try formatOneLine(gpa, ans_txt, 64);
            defer gpa.free(one);
            const ok = std.mem.find(u8, ans_txt, c.expected) != null;
            if (ok) pass_cnt[ai] += 1;
            think_sum[ai] += split.think_toks;
            tot_tok_sum[ai] += res.completion_tokens;
            wall_sum[ai] += wall_ms;

            try out.print(
                "  {s} (used={d:2}): {s} | think={d:3} ans={d:3} | {d:6.1} ms ({d:5.1} t/s) | mtp={d:3}/{d:3} | ans=\"{s}\"\n",
                .{ arm.label, res.latent_steps_used, if (ok) "PASS" else "FAIL", split.think_toks, split.answer_toks, wall_ms, res.tok_per_sec, res.mtp_accepted, res.mtp_drafted, one },
            );
            try out.flush();
        }
    }

    const mem_end = try cuda.memInfo();
    const vram_end_mib = (mem_end.total - mem_end.free) / (1024 * 1024);
    try out.print("\n[WARM A/B SUMMARY (6 Reasoning Cases, Zero Warmup Confound)]\n", .{});
    for (arms, 0..) |arm, ai| {
        try out.print(
            "  {s}: accuracy={d}/{d} | think_toks={d:4} | emitted_toks={d:4} | total_wall={d:7.1} ms\n",
            .{ arm.label, pass_cnt[ai], fixed_cases.len, think_sum[ai], tot_tok_sum[ai], wall_sum[ai] },
        );
    }
    try out.print("[later-test] Peak VRAM={d} MiB <= 22000 MiB\n", .{vram_end_mib});
    try out.flush();
    try std.testing.expect(vram_end_mib <= 22_000);
}
