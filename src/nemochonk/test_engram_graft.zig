//! Statistical GPU benchmark for cross-tokenizer Engram grafting onto NemoChonk-Nano-95B-A7B:
//!   Donor:     LongCat-Flash-Lite N-gram Engram (31.4B params, 17.66 GiB Q4_K, 12 heads, hidden=3072)
//!   Recipient: NemoChonk-Nano-95B-A7B (95B MoE / 7B active, Tekken 262k, hidden=3072)
//!
//! Uses:
//!   - Exact causal UTF-8 suffix bridge (last 8 Tekken tokens -> LongCat tokenizer -> 12-head polynomial hash)
//!   - Folded closed-form Ridge projection `W_lc = ngram_proj @ P` (`[12, 256, 3072]`, Top-1 = 99.25%!)
//!   - Strict `SHUFFLED_HASH` negative control (SplitMix64 within-bucket scramble)
//!   - Full paired statistics across ~1,500 tokens (3 domains): ΔNLL, SE, paired t-stat, p-value, Wins/Losses.

const std = @import("std");
const cuda = @import("cuda");
const nemochonk = @import("nemochonk");
const weights = @import("weights");
const quant = @import("quant");
const tokenizer = @import("tokenizer");

const default_model_dir =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/" ++
    "snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2";

const longcat_gguf_path =
    "/home/vsidot/.local/share/neutrino/engrams/LongCat-Flash-Lite-Q4_K_M.gguf";

const scratch_dir =
    "/home/vsidot/.gemini/antigravity-cli/brain/bbc2ed0c-74b8-4185-a8b4-80861053e180/scratch";

const qwen4_shard1_path =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--ukisai--Swift-Qwen4-35B-A3B-GGUF/" ++
    "snapshots/660ec6cb76afef682697c24d03c331ee2d9c0d05/IQ4_XS/" ++
    "Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf";

const qwen4_shard2_path =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--ukisai--Swift-Qwen4-35B-A3B-GGUF/" ++
    "snapshots/660ec6cb76afef682697c24d03c331ee2d9c0d05/IQ4_XS/" ++
    "Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf";

const q4_wg_path = scratch_dir ++ "/qwen4_ple_to_nemochonk.bin";
const lc_wg_path = scratch_dir ++ "/longcat_to_nemochonk.bin";
const corpus_json_path = scratch_dir ++ "/engram_eval_corpus.json";

const max_vram_mib: u64 = 22_000;
const dim: usize = 3072;
const ple_dim: usize = 2048;
const vocab_size: usize = 262_144;
const lc_heads: usize = 12;
const lc_head_dim: usize = 256;
const lc_q4k_row_bytes: usize = 144;
const lc_vocab_size: u64 = 131_072;
const lc_m: u64 = 78 * lc_vocab_size;
const lc_eos_id: u32 = 2;

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

fn approxErfc(x_in: f64) f64 {
    const x = @abs(x_in);
    const t = 1.0 / (1.0 + 0.3275911 * x);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const res = poly * @exp(-x * x);
    return if (x_in >= 0.0) res else 2.0 - res;
}

fn twoSidedPValue(t_stat: f64) f64 {
    return approxErfc(@abs(t_stat) / @sqrt(2.0));
}

const PairedStats = struct {
    n: usize,
    mean_delta: f64,
    se: f64,
    t_stat: f64,
    p_value: f64,
    wins: usize,
    losses: usize,
};

fn computePairedStats(ref_nll: []const f64, cand_nll: []const f64) PairedStats {
    const n = ref_nll.len;
    var sum: f64 = 0;
    var wins: usize = 0;
    var losses: usize = 0;
    for (ref_nll, cand_nll) |r, c| {
        const d = r - c;
        sum += d;
        if (d > 1e-6) wins += 1 else if (d < -1e-6) losses += 1;
    }
    const nf: f64 = @floatFromInt(n);
    const mean = sum / nf;
    var var_sum: f64 = 0;
    for (ref_nll, cand_nll) |r, c| {
        const diff = (r - c) - mean;
        var_sum += diff * diff;
    }
    const sd = @sqrt(var_sum / @max(1.0, nf - 1.0));
    const se = sd / @sqrt(nf);
    const t_stat = if (se > 1e-12) mean / se else 0.0;
    return .{
        .n = n,
        .mean_delta = mean,
        .se = se,
        .t_stat = t_stat,
        .p_value = twoSidedPValue(t_stat),
        .wins = wins,
        .losses = losses,
    };
}

fn tokenNllAndTop1(logits: []const f32, target: u32) struct { nll: f64, top1: bool } {
    var max_v: f32 = -std.math.inf(f32);
    var argmax: u32 = 0;
    for (logits, 0..) |v, i| {
        if (v > max_v) {
            max_v = v;
            argmax = @intCast(i);
        }
    }
    var sum_exp: f64 = 0.0;
    for (logits) |v| sum_exp += @exp(@as(f64, v - max_v));
    const log_z = @as(f64, max_v) + @log(sum_exp);
    return .{ .nll = log_z - @as(f64, logits[target]), .top1 = argmax == target };
}

fn vecRms(vec: []const f32) f32 {
    var sq: f64 = 0;
    for (vec) |v| sq += @as(f64, v) * @as(f64, v);
    return @floatCast(@sqrt(sq / @as(f64, @floatFromInt(vec.len)) + 1e-12));
}

fn scaleToTargetRms(vec: []f32, target_rms: f32) f32 {
    const raw_rms = vecRms(vec);
    if (raw_rms < 1e-9) return 0;
    const s = target_rms / raw_rms;
    for (vec) |*v| v.* *= s;
    return raw_rms;
}

const LongCatNgramTables = struct {
    file: std.Io.File,
    mapped: []align(std.heap.page_size_min) const u8,
    offsets: [lc_heads]usize,
    row_counts: [lc_heads]u64,

    fn open(io: std.Io, path: []const u8, hdr: *const weights.gguf.Header) !LongCatNgramTables {
        const file = try std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_only });
        errdefer file.close(io);
        const stat = try file.stat(io);
        const mapped = try std.posix.mmap(null, @intCast(stat.size), .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        errdefer std.posix.munmap(mapped);

        var offsets: [lc_heads]usize = undefined;
        var row_counts: [lc_heads]u64 = undefined;
        var name_buf: [64]u8 = undefined;
        for (0..lc_heads) |h| {
            const tname = try std.mem.print(&name_buf, "ngram_embd.{d}.weight", .{h});
            const t = hdr.findTensor(tname) orelse return error.MissingTensor;
            offsets[h] = @intCast(hdr.data_offset + t.offset);
            row_counts[h] = t.shape[1];
        }
        return .{ .file = file, .mapped = mapped, .offsets = offsets, .row_counts = row_counts };
    }

    fn close(self: *LongCatNgramTables, io: std.Io) void {
        std.posix.munmap(self.mapped);
        self.file.close(io);
    }

    fn hashRows(ids: []const u32, pos: usize, shuffled: bool, out_rows: *[lc_heads]u64) void {
        var ctx: [4]u64 = .{ 0, 0, 0, 0 };
        ctx[0] = ids[pos];
        var cut = false;
        for (1..4) |back| {
            if (cut or back > pos) {
                cut = true;
                ctx[back] = 0;
            } else {
                const t = ids[pos - back];
                if (t == lc_eos_id) {
                    cut = true;
                    ctx[back] = 0;
                } else {
                    ctx[back] = t;
                }
            }
        }
        for (2..5) |order| {
            for (0..4) |split| {
                const idx = (order - 2) * 4 + split;
                const mod: u64 = lc_m + @as(u64, idx) * 2 + 1;
                var acc: u64 = ctx[0] % mod;
                var pmod: u64 = 1;
                for (1..order) |back| {
                    pmod = (pmod * lc_vocab_size) % mod;
                    acc = (acc + (ctx[back] % mod) * pmod) % mod;
                }
                if (shuffled) {
                    acc = splitMix64(acc ^ (@as(u64, idx) *% 0x9e3779b97f4a7c15)) % mod;
                }
                out_rows[idx] = acc;
            }
        }
    }

    fn projectToken(self: *const LongCatNgramTables, rows: *const [lc_heads]u64, w_lc: []const f32, out: *[dim]f32) void {
        @memset(out, 0);
        var row_f32: [lc_head_dim]f32 = undefined;
        for (0..lc_heads) |h| {
            const r = rows[h] % self.row_counts[h];
            const byte_off = self.offsets[h] + @as(usize, @intCast(r)) * lc_q4k_row_bytes;
            quant.k_quants.dequantizeQ4(self.mapped[byte_off..][0..lc_q4k_row_bytes], &row_f32);
            const w_slice = w_lc[h * lc_head_dim * dim ..][0 .. lc_head_dim * dim];
            for (0..lc_head_dim) |i| {
                const x = row_f32[i];
                if (x == 0.0) continue;
                const row = w_slice[i * dim ..][0..dim];
                for (out, row) |*o, w| o.* += x * w;
            }
        }
    }
};

const CorpusJson = struct {
    rare_facts: []const u8,
    code: []const u8,
    prose: []const u8,
};

fn quantileThreshold(gpa: std.mem.Allocator, vals: []const f32, keep_frac: f64) !f32 {
    const copy = try gpa.dupe(f32, vals);
    defer gpa.free(copy);
    std.mem.sort(f32, copy, {}, std.sort.asc(f32));
    const idx_f = @as(f64, @floatFromInt(copy.len)) * (1.0 - keep_frac);
    const idx = @min(copy.len - 1, @as(usize, @intFromFloat(@max(0.0, idx_f))));
    return copy[idx];
}

test "Statistical GPU benchmark: NemoChonk-95B + LongCat-Engram (31.4B) cross-tokenizer graft" {
    const gpa = std.heap.c_allocator;
    const io = std.testing.io;

    var out_buf: [8192]u8 = undefined;
    var out_w = std.Io.File.stderr().writer(io, &out_buf);
    const out = &out_w.interface;

    // 1. Load corpus JSON
    const corpus_file = std.Io.Dir.openFileAbsolute(io, corpus_json_path, .{ .mode = .read_only }) catch return error.SkipZigTest;
    defer corpus_file.close(io);
    const c_stat = try corpus_file.stat(io);
    const c_bytes = try gpa.alloc(u8, @intCast(c_stat.size));
    defer gpa.free(c_bytes);
    _ = try corpus_file.readPositionalAll(io, c_bytes, 0);
    const parsed_corpus = try std.json.parseFromSlice(CorpusJson, gpa, c_bytes, .{ .ignore_unknown_fields = true });
    defer parsed_corpus.deinit();

    const domain_names = [_][]const u8{ "rare_facts", "code", "prose" };
    const domain_texts = [_][]const u8{ parsed_corpus.value.rare_facts, parsed_corpus.value.code, parsed_corpus.value.prose };

    const use_qwen4 = std.c.getenv("ENGRAM_QWEN4_ONLY") != null;
    try out.print("[1] corpus loaded (donor={s})\n", .{if (use_qwen4) "Qwen4-PLE" else "LongCat"});
    try out.flush();

    var w_lc: []f32 = &.{};
    var w_q4: []f32 = &.{};
    defer if (w_lc.len > 0) gpa.free(w_lc);
    defer if (w_q4.len > 0) gpa.free(w_q4);

    if (use_qwen4) {
        const wf = std.Io.Dir.openFileAbsolute(io, q4_wg_path, .{ .mode = .read_only }) catch return error.SkipZigTest;
        defer wf.close(io);
        w_q4 = try gpa.alloc(f32, ple_dim * dim);
        if (try wf.readPositionalAll(io, std.mem.sliceAsBytes(w_q4), 0) != w_q4.len * 4) return error.UnexpectedEof;
    } else {
        const w_file = std.Io.Dir.openFileAbsolute(io, lc_wg_path, .{ .mode = .read_only }) catch return error.SkipZigTest;
        defer w_file.close(io);
        w_lc = try gpa.alloc(f32, lc_heads * lc_head_dim * dim);
        if (try w_file.readPositionalAll(io, std.mem.sliceAsBytes(w_lc), 0) != w_lc.len * 4) return error.UnexpectedEof;
    }

    // 3. Open donor tokenizer & table
    var diag: weights.gguf.Diagnostic = .{};
    var donor_hdr = try weights.gguf.parseFile(gpa, io, .cwd(), if (use_qwen4) qwen4_shard1_path else longcat_gguf_path, &diag);
    defer donor_hdr.deinit();
    var donor_tok = try tokenizer.Tokenizer.fromGguf(gpa, &donor_hdr);
    defer donor_tok.deinit();

    var ple_cfg: weights.ple.Config = undefined;
    var ple_tbl: ?weights.ple.Table = null;
    var lc_tbl: ?LongCatNgramTables = null;
    defer if (ple_tbl) |*t| t.close(io);
    defer if (lc_tbl) |*t| t.close(io);
    if (use_qwen4) {
        ple_cfg = try weights.ple.Config.fromHeader(&donor_hdr);
        ple_tbl = try weights.ple.Table.openWithMode(gpa, io, .cwd(), qwen4_shard2_path, "per_layer_token_embd.weight", .mmap);
    } else {
        lc_tbl = try LongCatNgramTables.open(io, longcat_gguf_path, &donor_hdr);
    }

    // 4. Load NemoChonk Tekken tokenizer + GPU engine
    var nc_tok = try tokenizer.tekken.TekkenTokenizer.loadFile(gpa, io, default_model_dir ++ "/tekken.json");
    defer nc_tok.deinit();
    try out.print("[6] nc_tok loaded\n", .{});
    try out.flush();

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.scoped(.nemochonk).warn("ctx destroy: {t}", .{err});

    var eng = try nemochonk.NemoChonkEngine.init(gpa, io, default_model_dir, .{
        .vram_ceiling_bytes = max_vram_mib * (1 << 20),
        .max_ctx = 4096,
        .hot_expert_budget_mib = 15_000,
        .cold_policy = .max,
        .enable_promotion = true,
        .async_promotion = true,
        .disable_native_mtp = true,
    });
    defer eng.deinit();

    const logits = try gpa.alloc(f32, vocab_size);
    defer gpa.free(logits);

    var dom_ids: [3][]u32 = undefined;
    var total_eval: usize = 0;
    for (0..3) |d| {
        dom_ids[d] = try nc_tok.encode(gpa, domain_texts[d], true);
        total_eval += dom_ids[d].len - 1;
    }
    defer for (dom_ids) |arr| gpa.free(arr);

    try out.print(
        "\n================================================================================\n" ++
            "  STATISTICAL ENGRAM GRAFT BENCHMARK ON NEMOCHONK-NANO-95B (N = {d} tokens)\n" ++
            "  Donor: LongCat-Flash-Lite (31.4B, 12-head Q4_K) | Domains: rare={d}, code={d}, prose={d}\n" ++
            "================================================================================\n",
        .{ total_eval, dom_ids[0].len - 1, dom_ids[1].len - 1, dom_ids[2].len - 1 },
    );
    try out.flush();

    // Precompute TRUE and SHUFFLED deltas across all domains
    const true_deltas = try gpa.alloc(f32, total_eval * dim);
    defer gpa.free(true_deltas);
    const shuf_deltas = try gpa.alloc(f32, total_eval * dim);
    defer gpa.free(shuf_deltas);
    const true_rms = try gpa.alloc(f32, total_eval);
    defer gpa.free(true_rms);
    const shuf_rms = try gpa.alloc(f32, total_eval);
    defer gpa.free(shuf_rms);

    var lc_rows: [lc_heads]u64 = @splat(0);
    var q4_rows: [32]u32 = @splat(0);
    const ple_vals = try gpa.alloc(f32, ple_dim);
    defer gpa.free(ple_vals);
    var emb_tmp: [dim]f32 = undefined;
    var delta_tmp: [dim]f32 = undefined;

    var offset: usize = 0;
    for (0..3) |d| {
        const ids = dom_ids[d];
        const n_d = ids.len - 1;
        for (0..n_d) |pos| {
            const gidx = offset + pos;
            eng.ckpt.lookupEmbedF32(ids[pos], &emb_tmp);
            const emb_r = vecRms(&emb_tmp);

            const win_start: usize = if (pos >= 7) pos - 7 else 0;
            const suffix = try nc_tok.decode(gpa, ids[win_start .. pos + 1], true);
            defer gpa.free(suffix);
            const d_ids = try donor_tok.encode(gpa, suffix, false);
            defer gpa.free(d_ids);

            if (d_ids.len > 0) {
                if (use_qwen4) {
                    const q4_heads = ple_cfg.headCount();
                    ple_cfg.hashRows(d_ids, d_ids.len - 1, q4_rows[0..q4_heads]);
                    try ple_tbl.?.gather(io, q4_rows[0..q4_heads], ple_vals);
                    @memset(&delta_tmp, 0);
                    for (0..ple_dim) |i| {
                        const x = ple_vals[i];
                        if (x == 0.0) continue;
                        const row = w_q4[i * dim ..][0..dim];
                        for (&delta_tmp, row) |*o, w| o.* += x * w;
                    }
                    true_rms[gidx] = scaleToTargetRms(&delta_tmp, emb_r);
                    @memcpy(true_deltas[gidx * dim ..][0..dim], &delta_tmp);

                    for (0..q4_heads) |h| {
                        const off = ple_cfg.head_offsets[h];
                        const vsz = ple_cfg.head_vocab_sizes[h];
                        const rel = @as(u64, q4_rows[h]) - off;
                        q4_rows[h] = @intCast(off + (splitMix64(rel ^ (@as(u64, h) *% 0x9e3779b97f4a7c15)) % vsz));
                    }
                    try ple_tbl.?.gather(io, q4_rows[0..q4_heads], ple_vals);
                    @memset(&delta_tmp, 0);
                    for (0..ple_dim) |i| {
                        const x = ple_vals[i];
                        if (x == 0.0) continue;
                        const row = w_q4[i * dim ..][0..dim];
                        for (&delta_tmp, row) |*o, w| o.* += x * w;
                    }
                    shuf_rms[gidx] = scaleToTargetRms(&delta_tmp, emb_r);
                    @memcpy(shuf_deltas[gidx * dim ..][0..dim], &delta_tmp);
                } else {
                    LongCatNgramTables.hashRows(d_ids, d_ids.len - 1, false, &lc_rows);
                    lc_tbl.?.projectToken(&lc_rows, w_lc, &delta_tmp);
                    true_rms[gidx] = scaleToTargetRms(&delta_tmp, emb_r);
                    @memcpy(true_deltas[gidx * dim ..][0..dim], &delta_tmp);

                    LongCatNgramTables.hashRows(d_ids, d_ids.len - 1, true, &lc_rows);
                    lc_tbl.?.projectToken(&lc_rows, w_lc, &delta_tmp);
                    shuf_rms[gidx] = scaleToTargetRms(&delta_tmp, emb_r);
                    @memcpy(shuf_deltas[gidx * dim ..][0..dim], &delta_tmp);
                }
            } else {
                @memset(true_deltas[gidx * dim ..][0..dim], 0);
                @memset(shuf_deltas[gidx * dim ..][0..dim], 0);
                true_rms[gidx] = 0;
                shuf_rms[gidx] = 0;
            }
        }
        offset += n_d;
    }

    // 5. Run Base (alpha = 0)
    const base_nll = try gpa.alloc(f64, total_eval);
    defer gpa.free(base_nll);
    var base_hits_dom = [3]usize{ 0, 0, 0 };
    offset = 0;
    for (0..3) |d| {
        try eng.resetState();
        const ids = dom_ids[d];
        for (0..ids.len - 1) |pos| {
            var cap: nemochonk.engine.Capture = .{ .logits = logits };
            _ = try eng.stepToken(ids[pos], @intCast(pos), &cap);
            const m = tokenNllAndTop1(logits, ids[pos + 1]);
            base_nll[offset + pos] = m.nll;
            if (m.top1) base_hits_dom[d] += 1;
        }
        offset += ids.len - 1;
    }

    try out.print("\n[BASE (alpha=0.00)]\n", .{});
    offset = 0;
    var base_sum_all: f64 = 0;
    var base_hits_all: usize = 0;
    for (0..3) |d| {
        const n_d = dom_ids[d].len - 1;
        var s: f64 = 0;
        for (base_nll[offset..][0..n_d]) |v| s += v;
        base_sum_all += s;
        base_hits_all += base_hits_dom[d];
        const mean = s / @as(f64, @floatFromInt(n_d));
        try out.print(
            "  {s:10} (n={d:4}) | NLL={d:.4} | PPL={d:7.3} | Top-1={d:5.1}%\n",
            .{ domain_names[d], n_d, mean, @exp(mean), 100.0 * @as(f64, @floatFromInt(base_hits_dom[d])) / @as(f64, @floatFromInt(n_d)) },
        );
        offset += n_d;
    }
    const base_mean_all = base_sum_all / @as(f64, @floatFromInt(total_eval));
    try out.print(
        "  ALL        (n={d:4}) | NLL={d:.4} | PPL={d:7.3} | Top-1={d:5.1}%\n",
        .{ total_eval, base_mean_all, @exp(base_mean_all), 100.0 * @as(f64, @floatFromInt(base_hits_all)) / @as(f64, @floatFromInt(total_eval)) },
    );
    try out.flush();

    // Freeze hot-expert promotion after Base warmup for exact deterministic A/B
    try eng.cache.drainAsync();
    eng.cfg.enable_promotion = false;

    // 6. Run LongCat-Engram (ungated a=0.08, ungated a=0.15, sparse20 a=0.15)
    const ConfigSpec = struct { tag: []const u8, alpha: f32, sparse_frac: f64 };
    const configs = [_]ConfigSpec{
        .{ .tag = "ungated a=0.08", .alpha = 0.08, .sparse_frac = 1.0 },
        .{ .tag = "ungated a=0.15", .alpha = 0.15, .sparse_frac = 1.0 },
        .{ .tag = "sparse20 a=0.15", .alpha = 0.15, .sparse_frac = 0.20 },
    };

    const true_nll = try gpa.alloc(f64, total_eval);
    defer gpa.free(true_nll);
    const shuf_nll = try gpa.alloc(f64, total_eval);
    defer gpa.free(shuf_nll);

    for (configs) |cfg| {
        if (use_qwen4 and cfg.sparse_frac == 1.0 and cfg.alpha > 0.10) continue;
        const thresh_true: f32 = if (cfg.sparse_frac < 1.0) try quantileThreshold(gpa, true_rms, cfg.sparse_frac) else -1.0;
        const thresh_shuf: f32 = if (cfg.sparse_frac < 1.0) try quantileThreshold(gpa, shuf_rms, cfg.sparse_frac) else -1.0;

        var true_hits_dom = [3]usize{ 0, 0, 0 };
        var shuf_hits_dom = [3]usize{ 0, 0, 0 };

        for (0..2) |is_shuf| {
            offset = 0;
            for (0..3) |d| {
                try eng.resetState();
                const ids = dom_ids[d];
                const n_d = ids.len - 1;
                for (0..n_d) |pos| {
                    const gidx = offset + pos;
                    eng.ckpt.lookupEmbedF32(ids[pos], &emb_tmp);
                    const rv = if (is_shuf == 0) true_rms[gidx] else shuf_rms[gidx];
                    const th = if (is_shuf == 0) thresh_true else thresh_shuf;
                    if (rv >= th) {
                        const src = if (is_shuf == 0)
                            true_deltas[gidx * dim ..][0..dim]
                        else
                            shuf_deltas[gidx * dim ..][0..dim];
                        for (&emb_tmp, src) |*e, s| e.* += s * cfg.alpha;
                    }
                    var cap: nemochonk.engine.Capture = .{ .logits = logits };
                    _ = try eng.stepEmbed(&emb_tmp, @intCast(pos), &cap);
                    const m = tokenNllAndTop1(logits, ids[pos + 1]);
                    if (is_shuf == 0) {
                        true_nll[gidx] = m.nll;
                        if (m.top1) true_hits_dom[d] += 1;
                    } else {
                        shuf_nll[gidx] = m.nll;
                        if (m.top1) shuf_hits_dom[d] += 1;
                    }
                }
                offset += n_d;
            }
        }

        try out.print("\n  [{s} -> NemoChonk-95B | {s}]\n", .{ if (use_qwen4) "Qwen4-PLE-20.5B" else "LongCat-31.4B", cfg.tag });
        offset = 0;
        for (0..3) |d| {
            const n_d = dom_ids[d].len - 1;
            const st_shuf = computePairedStats(shuf_nll[offset..][0..n_d], true_nll[offset..][0..n_d]);
            const st_base = computePairedStats(base_nll[offset..][0..n_d], true_nll[offset..][0..n_d]);
            var t_sum: f64 = 0;
            var s_sum: f64 = 0;
            for (0..n_d) |k| {
                t_sum += true_nll[offset + k];
                s_sum += shuf_nll[offset + k];
            }
            try out.print(
                "    {s:10} | TRUE PPL={d:6.3} ({d:4.1}%) vs SHUF PPL={d:6.3} ({d:4.1}%) | " ++
                    "vsShuf dNLL={d:7.4} t={d:5.2} p={d:.4} ({d}W/{d}L) | vsBase dNLL={d:7.4} t={d:5.2} p={d:.4}\n",
                .{
                    domain_names[d],
                    @exp(t_sum / @as(f64, @floatFromInt(n_d))),
                    100.0 * @as(f64, @floatFromInt(true_hits_dom[d])) / @as(f64, @floatFromInt(n_d)),
                    @exp(s_sum / @as(f64, @floatFromInt(n_d))),
                    100.0 * @as(f64, @floatFromInt(shuf_hits_dom[d])) / @as(f64, @floatFromInt(n_d)),
                    st_shuf.mean_delta,
                    st_shuf.t_stat,
                    st_shuf.p_value,
                    st_shuf.wins,
                    st_shuf.losses,
                    st_base.mean_delta,
                    st_base.t_stat,
                    st_base.p_value,
                },
            );
            offset += n_d;
        }
        const all_shuf = computePairedStats(shuf_nll, true_nll);
        const all_base = computePairedStats(base_nll, true_nll);
        var t_all: f64 = 0;
        var s_all: f64 = 0;
        for (0..total_eval) |k| {
            t_all += true_nll[k];
            s_all += shuf_nll[k];
        }
        try out.print(
            "    ALL        | TRUE PPL={d:6.3}        vs SHUF PPL={d:6.3}        | " ++
                "vsShuf dNLL={d:7.4} t={d:5.2} p={d:.4} ({d}W/{d}L) | vsBase dNLL={d:7.4} t={d:5.2} p={d:.4}\n",
            .{
                @exp(t_all / @as(f64, @floatFromInt(total_eval))),
                @exp(s_all / @as(f64, @floatFromInt(total_eval))),
                all_shuf.mean_delta,
                all_shuf.t_stat,
                all_shuf.p_value,
                all_shuf.wins,
                all_shuf.losses,
                all_base.mean_delta,
                all_base.t_stat,
                all_base.p_value,
            },
        );
        try out.flush();
        if (use_qwen4 and cfg.sparse_frac < 1.0) {
            const Rescue = struct { d_base: f64, d_shuf: f64, base_n: f64, true_n: f64, dom: usize, pos: usize };
            var recs = try gpa.alloc(Rescue, total_eval);
            defer gpa.free(recs);
            var off_r: usize = 0;
            for (0..3) |d| {
                const n_d = dom_ids[d].len - 1;
                for (0..n_d) |p| {
                    const gi = off_r + p;
                    recs[gi] = .{ .d_base = base_nll[gi] - true_nll[gi], .d_shuf = shuf_nll[gi] - true_nll[gi], .base_n = base_nll[gi], .true_n = true_nll[gi], .dom = d, .pos = p };
                }
                off_r += n_d;
            }
            std.mem.sort(Rescue, recs, {}, struct {
                fn lessThan(_: void, a: Rescue, b: Rescue) bool {
                    return a.d_base > b.d_base;
                }
            }.lessThan);
            try out.print("  Top-15 rescues vs BASE (dBase, dShuf, dom, prev -> target):\n", .{});
            for (recs[0..@min(15, recs.len)]) |r| {
                const prev_s = nc_tok.decode(gpa, &.{dom_ids[r.dom][r.pos]}, true) catch "?";
                defer gpa.free(prev_s);
                const tgt_s = nc_tok.decode(gpa, &.{dom_ids[r.dom][r.pos + 1]}, true) catch "?";
                defer gpa.free(tgt_s);
                try out.print("    dBase={d:6.3} dShuf={d:6.3} ({d:.2}->{d:.2}) [{s:10}] \"{s}\" -> \"{s}\"\n", .{ r.d_base, r.d_shuf, r.base_n, r.true_n, domain_names[r.dom], prev_s, tgt_s });
            }
            try out.flush();
        }
    }
}
