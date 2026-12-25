//! Experimental mechanistic probe & 3-arm ablation for Qwen4-35B-A3B's native
//! PLE / Engram (`blk.1`, 20.5B params, 10.73 GiB IQ4_NL).
//!
//! Measures in one GPU run (0 downloads):
//!   1. `blk.1` mHC stream RMS norms (`1 / ple_q_scale[0..3]`) before PLE.
//!   2. Per-token `ple_gate[0..3]` distribution and highest/lowest-gating tokens.
//!   3. Exact 3-arm teacher-forced NLL, PPL, and Top-1 accuracy across domains:
//!        - Native PLE   (real 20.5B N-gram lookup)
//!        - Zero PLE     (ple_embd = 0)
//!        - Shuffled PLE (SplitMix64 within-bucket row scramble, NemoSand control)
//!   4. Biggest individual token NLL rescues (Native vs Shuffled).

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
const hc_mult = dims.hc_mult;
const vocab_size = dims.vocab;

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

const Arm = enum {
    native,
    zero,
    shuffled,

    fn label(self: Arm) []const u8 {
        return switch (self) {
            .native => "Native PLE  ",
            .zero => "Zero PLE    ",
            .shuffled => "Shuffled PLE",
        };
    }
};

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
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

    fn gatherArm(self: *PleSource, ids: []const u32, pos: usize, arm: Arm) ![]const f32 {
        if (arm == .zero) {
            @memset(self.values, 0);
            return self.values;
        }
        const heads = self.cfg.headCount();
        self.cfg.hashRows(ids, pos, self.rows[0..heads]);
        if (arm == .shuffled) {
            for (0..heads) |h| {
                const off = self.cfg.head_offsets[h];
                const vsz = self.cfg.head_vocab_sizes[h];
                const rel = @as(u64, self.rows[h]) - off;
                const scrambled = splitMix64(rel ^ (@as(u64, h) *% 0x9e3779b97f4a7c15)) % vsz;
                self.rows[h] = @intCast(off + scrambled);
            }
        }
        try self.table.gather(io, self.rows[0..heads], self.values);
        return self.values;
    }
};

const Domain = struct {
    name: []const u8,
    text: []const u8,
};

const domains = [_]Domain{
    .{
        .name = "rare_facts",
        .text = "In ISO/IEC 9899:2024 (C23), the grammar nonterminal for standard attributes is attribute-specifier-sequence. " ++
            "The Wittig reaction converts an aldehyde or ketone into an alkene using a triphenylphosphonium ylide. " ++
            "The Chandrasekhar limit is approximately 1.44 solar masses. " ++
            "In Vulkan, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR synchronizes ray tracing builds. " ++
            "The Treaty of Westphalia in 1648 ended the Thirty Years War. " ++
            "The capital of Burkina Faso is Ouagadougou and the capital of Kyrgyzstan is Bishkek. " ++
            "In Riemannian geometry, the Bianchi identity states that the covariant derivative of the Riemann curvature tensor satisfies cyclic symmetry.",
    },
    .{
        .name = "code",
        .text = "pub fn hashRows(self: *const Config, tokens: []const u32, pos: usize, out: []u32) void {\n" ++
            "    var mixed: u64 = ctx[0] *% self.multipliers[0];\n" ++
            "    for (1..n) |j| mixed ^= ctx[j] *% self.multipliers[j];\n" ++
            "    out[head] = @intCast(mixed % self.head_vocab_sizes[head] + self.head_offsets[head]);\n" ++
            "}\n" ++
            "def ridge_align(X, Y, lam=1.0):\n" ++
            "    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)\n",
    },
    .{
        .name = "french",
        .text = "La bataille de Marignan a eu lieu en 1515 sous le règne de François Ier. " ++
            "Dans l'architecture des processeurs graphiques NVIDIA Ampere (sm_86), les instructions HMMA et IMMA exploitent les Tensor Cores, " ++
            "tandis que la bande passante mémoire HBM de la RTX 3090 culmine à 936 Go/s. " ++
            "Le théorème de Pythagore relie les longueurs des côtés d'un triangle rectangle.",
    },
};

fn tokenNllAndTop1(logits: []const f32, target: u32) struct { nll: f64, top1: bool, entropy: f64 } {
    var max_v: f32 = -std.math.inf(f32);
    var argmax: u32 = 0;
    for (logits, 0..) |v, i| {
        if (v > max_v) {
            max_v = v;
            argmax = @intCast(i);
        }
    }
    var sum_exp: f64 = 0.0;
    for (logits) |v| {
        sum_exp += @exp(@as(f64, v - max_v));
    }
    const log_z = @as(f64, max_v) + @log(sum_exp);
    const nll = log_z - @as(f64, logits[target]);
    var ent: f64 = 0.0;
    const inv_z = 1.0 / sum_exp;
    for (logits) |v| {
        const p = @exp(@as(f64, v - max_v)) * inv_z;
        if (p > 1e-12) ent -= p * @log(p);
    }
    return .{ .nll = nll, .top1 = argmax == target, .entropy = ent };
}

const TokenRecord = struct {
    domain: []const u8,
    pos: usize,
    tok_id: u32,
    next_id: u32,
    nll_native: f64,
    nll_zero: f64,
    nll_shuffled: f64,
    gate: [hc_mult]f32,
};

test "probe Qwen4-35B native PLE gates, mHC RMS, and 3-arm NLL ablation" {
    const gpa = testing.allocator;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const sms: u32 = @intCast(try dev.attribute(.multiprocessor_count));
    var ctx = try cuda.Context.create(dev, .{});
    defer release(ctx.destroy());

    var diag: weights.gguf.Diagnostic = .{};
    var header = weights.gguf.parseFile(gpa, io, .cwd(), options.model_path, &diag) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("skipped: no weights file at {s}\n", .{options.model_path});
            return error.SkipZigTest;
        },
        else => |other| return other,
    };
    defer header.deinit();

    var tok = try tokenizer.Tokenizer.fromGguf(gpa, &header);
    defer tok.deinit();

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

    const logits = try gpa.alloc(f32, vocab_size);
    defer gpa.free(logits);

    const ple_gate_ptr = gpu.registerPtr("ple_gate", 0);
    const ple_q_scale_ptr = gpu.registerPtr("ple_q_scale", 0);

    var records: std.ArrayList(TokenRecord) = .empty;
    defer records.deinit(gpa);

    var rms_sum: [hc_mult]f64 = @splat(0);
    var gate_sum: [hc_mult]f64 = @splat(0);
    var gate_min: [hc_mult]f32 = @splat(1.0);
    var gate_max: [hc_mult]f32 = @splat(0.0);
    var total_probe_toks: usize = 0;

    std.debug.print("\n=== Qwen4-35B-A3B Native PLE (20.5B) 3-Arm Ablation & Mechanistic Probes ===\n", .{});

    for (domains) |dom| {
        const ids = try tok.encode(gpa, dom.text, false);
        defer gpa.free(ids);
        if (ids.len < 4) continue;

        const base_rec = records.items.len;
        for (0..ids.len - 1) |i| {
            try records.append(gpa, .{
                .domain = dom.name,
                .pos = i,
                .tok_id = ids[i],
                .next_id = ids[i + 1],
                .nll_native = 0,
                .nll_zero = 0,
                .nll_shuffled = 0,
                .gate = @splat(0),
            });
        }

        std.debug.print("\n--- Domain: {s} ({d} tokens) ---\n", .{ dom.name, ids.len });
        for ([_]Arm{ .native, .zero, .shuffled }) |arm| {
            try gpu.reset();
            try gpu.setRows(1);

            var sum_nll: f64 = 0;
            var sum_ent: f64 = 0;
            var hits: usize = 0;

            for (0..ids.len - 1) |pos| {
                const ple_vals = try ple.gatherArm(ids, pos, arm);
                try gpu.writeRows("ple_embd", std.mem.sliceAsBytes(ple_vals));
                const tok_arr = [_]u32{ids[pos]};
                try gpu.writeRows("tokens", std.mem.sliceAsBytes(&tok_arr));
                try gpu.run(.ops);
                try gpu.readRegister("logits", logits);

                const m = tokenNllAndTop1(logits, ids[pos + 1]);
                sum_nll += m.nll;
                sum_ent += m.entropy;
                if (m.top1) hits += 1;

                const rec = &records.items[base_rec + pos];
                switch (arm) {
                    .native => {
                        rec.nll_native = m.nll;
                        var g_buf: [hc_mult]f32 = undefined;
                        var q_buf: [hc_mult]f32 = undefined;
                        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&g_buf), ple_gate_ptr);
                        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&q_buf), ple_q_scale_ptr);
                        rec.gate = g_buf;
                        for (0..hc_mult) |s| {
                            const rms: f64 = if (q_buf[s] > 1e-8) 1.0 / @as(f64, q_buf[s]) else 0.0;
                            rms_sum[s] += rms;
                            gate_sum[s] += g_buf[s];
                            if (g_buf[s] < gate_min[s]) gate_min[s] = g_buf[s];
                            if (g_buf[s] > gate_max[s]) gate_max[s] = g_buf[s];
                        }
                        total_probe_toks += 1;
                    },
                    .zero => rec.nll_zero = m.nll,
                    .shuffled => rec.nll_shuffled = m.nll,
                }
            }

            const n_eval: f64 = @floatFromInt(ids.len - 1);
            const mean_nll = sum_nll / n_eval;
            const ppl = @exp(mean_nll);
            const acc = 100.0 * @as(f64, @floatFromInt(hits)) / n_eval;
            const mean_ent = sum_ent / n_eval;
            std.debug.print(
                "  {s} | NLL={d:.4} | PPL={d:7.3} | Top-1={d:5.1}% ({d}/{d}) | H={d:.3}\n",
                .{ arm.label(), mean_nll, ppl, acc, hits, ids.len - 1, mean_ent },
            );
        }
    }

    const n_tot: f64 = @floatFromInt(@max(1, total_probe_toks));
    std.debug.print("\n=== blk.1 mHC Stream Probes ({d} tokens, Native PLE) ===\n", .{total_probe_toks});
    for (0..hc_mult) |s| {
        std.debug.print(
            "  Stream {d}: mean pre-PLE RMS = {d:7.4} | ple_gate mean={d:.4} (min={d:.4}, max={d:.4})\n",
            .{ s, rms_sum[s] / n_tot, gate_sum[s] / n_tot, gate_min[s], gate_max[s] },
        );
    }

    // Print Top-12 biggest token NLL rescues (Shuffled - Native)
    const idx_arr = try gpa.alloc(usize, records.items.len);
    defer gpa.free(idx_arr);
    for (0..idx_arr.len) |i| idx_arr[i] = i;
    std.mem.sort(usize, idx_arr, records.items, struct {
        fn lessThan(recs: []const TokenRecord, a: usize, b: usize) bool {
            const da = recs[a].nll_shuffled - recs[a].nll_native;
            const db = recs[b].nll_shuffled - recs[b].nll_native;
            return da > db;
        }
    }.lessThan);

    std.debug.print("\n=== Top-12 Tokens Rescued by Native PLE (Shuffled NLL - Native NLL) ===\n", .{});
    const show = @min(12, idx_arr.len);
    for (0..show) |k| {
        const r = records.items[idx_arr[k]];
        const cur_s = tok.decode(gpa, &.{r.tok_id}) catch continue;
        defer gpa.free(cur_s);
        const nxt_s = tok.decode(gpa, &.{r.next_id}) catch continue;
        defer gpa.free(nxt_s);
        const g_mean = (r.gate[0] + r.gate[1] + r.gate[2] + r.gate[3]) * 0.25;
        std.debug.print(
            "  [{s:10}] delta={d:6.3} (nat={d:.2} zero={d:.2} shuf={d:.2}) gate={d:.3} | '{s}' -> '{s}'\n",
            .{ r.domain, r.nll_shuffled - r.nll_native, r.nll_native, r.nll_zero, r.nll_shuffled, g_mean, cur_s, nxt_s },
        );
    }
}
