//! Statistical GPU benchmark for cross-tokenizer Engram grafting onto Muse-Glimmer-1.5-30B:
//!   - Donor A: Qwen4-35B-A3B native PLE (20.5B params, 10.73 GiB IQ4_NL, 16 heads)
//!   - Donor B: LongCat-Flash-Lite N-gram Engram (31.4B params, 17.66 GiB Q4_K, 12 heads)
//!
//! Evaluates ~1,500+ tokens across 3 domains (`rare_facts`, `code`, `prose`) with:
//!   - Exact causal UTF-8 suffix bridge (last 8 Glimmer tokens -> donor tokenizer -> donor hash)
//!   - Folded closed-form Ridge projection (0 training, 0 MiB VRAM)
//!   - Strict `SHUFFLED_HASH` negative control (SplitMix64 within-bucket scramble)
//!   - Ungated + Sparse-gated (top-20% highest-norm sentinel) comparisons
//!   - Full paired statistics: ΔNLL, SE, paired t-stat, two-sided p-value, Wins/Losses, and Top-10 rescues.

const std = @import("std");
const cuda = @import("cuda");
const glimmer = @import("glimmer");
const weights = @import("weights");
const quant = @import("quant");
const tokenizer = @import("tokenizer");

const glimmer_gguf_path =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--meta-models--Muse-Glimmer-1.5-30B-GGUF/" ++
    "snapshots/916bf4e6737f6e99751310a7d4c569f21da516aa/" ++
    "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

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

const longcat_gguf_path =
    "/home/vsidot/.local/share/neutrino/engrams/LongCat-Flash-Lite-Q4_K_M.gguf";

const scratch_dir =
    "/home/vsidot/.gemini/antigravity-cli/brain/bbc2ed0c-74b8-4185-a8b4-80861053e180/scratch";

const q4_wg_path = scratch_dir ++ "/qwen4_ple_to_glimmer.bin";
const lc_wg_path = scratch_dir ++ "/longcat_to_glimmer.bin";
const corpus_json_path = scratch_dir ++ "/engram_eval_corpus.json";

const vram_limit_mib: u64 = 22_000;
const h_dim: usize = 6656;
const ple_dim: usize = 2048;
const lc_heads: usize = 12;
const lc_head_dim: usize = 256;
const lc_q4k_row_bytes: usize = 144;
const lc_vocab_size: u64 = 131_072;
const lc_m: u64 = 78 * lc_vocab_size; // 10_223_616
const lc_eos_id: u32 = 2;

fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Complementary error function approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7).
fn approxErfc(x_in: f64) f64 {
    const x = @abs(x_in);
    const t = 1.0 / (1.0 + 0.3275911 * x);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const res = poly * @exp(-x * x);
    return if (x_in >= 0.0) res else 2.0 - res;
}

/// Two-sided normal/large-df p-value from a paired t-statistic.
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

/// Computes paired statistics on `delta[i] = ref_nll[i] - cand_nll[i]` (positive = candidate is better).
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

fn matVecAdd(x_vec: []const f32, w_mat: []const f32, out: []f32, in_dim: usize, out_dim: usize) void {
    for (0..in_dim) |i| {
        const x = x_vec[i];
        if (x == 0.0) continue;
        const row = w_mat[i * out_dim ..][0..out_dim];
        for (out, row) |*o, w| o.* += x * w;
    }
}

/// Host-side mmap reader for LongCat-Flash-Lite's 12 Q4_K N-gram tables (`17.66 GiB`, 0 VRAM).
const LongCatNgramTables = struct {
    file: std.Io.File,
    mapped: []align(std.heap.page_size_min) const u8,
    offsets: [lc_heads]usize,
    row_counts: [lc_heads]u64,

    fn open(io: std.Io, path: []const u8, hdr: *const weights.gguf.Header) !LongCatNgramTables {
        const file = try std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_only });
        errdefer file.close(io);
        const stat = try file.stat(io);
        const map_len: usize = @intCast(stat.size);
        const mapped = try std.posix.mmap(null, map_len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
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

    /// Exact LongCat-Flash-Lite polynomial rolling hash (matches `modeling_longcat_ngram.py`).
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

    /// Gathers & dequantizes all 12 Q4_K rows (144 B each) and projects through folded `W_lc` (`[12, 256, h_dim]`).
    fn projectToken(self: *const LongCatNgramTables, rows: *const [lc_heads]u64, w_lc: []const f32, out: []f32) void {
        @memset(out, 0);
        var row_f32: [lc_head_dim]f32 = undefined;
        for (0..lc_heads) |h| {
            const r = rows[h] % self.row_counts[h];
            const byte_off = self.offsets[h] + @as(usize, @intCast(r)) * lc_q4k_row_bytes;
            quant.k_quants.dequantizeQ4(self.mapped[byte_off..][0..lc_q4k_row_bytes], &row_f32);
            const w_slice = w_lc[h * lc_head_dim * h_dim ..][0 .. lc_head_dim * h_dim];
            matVecAdd(&row_f32, w_slice, out, lc_head_dim, h_dim);
        }
    }
};

fn loadFloatBin(gpa: std.mem.Allocator, io: std.Io, path: []const u8, n_floats: usize) ![]f32 {
    const f = try std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_only });
    defer f.close(io);
    const buf = try gpa.alloc(f32, n_floats);
    errdefer gpa.free(buf);
    const bytes = std.mem.sliceAsBytes(buf);
    const got = try f.readPositionalAll(io, bytes, 0);
    if (got != bytes.len) return error.UnexpectedEof;
    return buf;
}

const CorpusJson = struct {
    rare_facts: []const u8,
    code: []const u8,
    prose: []const u8,
};

const DonorBank = struct {
    name: []const u8,
    true_deltas: []f32, // [n_total * h_dim], scaled to unit emb_rms
    shuf_deltas: []f32,
    true_raw_rms: []f32, // raw unscaled norm (used as sparse sentinel gate)
    shuf_raw_rms: []f32,

    fn deinit(self: *DonorBank, gpa: std.mem.Allocator) void {
        gpa.free(self.true_deltas);
        gpa.free(self.shuf_deltas);
        gpa.free(self.true_raw_rms);
        gpa.free(self.shuf_raw_rms);
    }
};

fn quantileThreshold(gpa: std.mem.Allocator, vals: []const f32, keep_frac: f64) !f32 {
    const copy = try gpa.dupe(f32, vals);
    defer gpa.free(copy);
    std.mem.sort(f32, copy, {}, std.sort.asc(f32));
    const idx_f = @as(f64, @floatFromInt(copy.len)) * (1.0 - keep_frac);
    const idx = @min(copy.len - 1, @as(usize, @intFromFloat(@max(0.0, idx_f))));
    return copy[idx];
}

test "Statistical GPU benchmark: Muse-Glimmer-30B + Qwen4-PLE (20.5B) vs LongCat-Engram (31.4B)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var out_buf: [8192]u8 = undefined;
    var out_w = std.Io.File.stderr().writer(io, &out_buf);
    const out = &out_w.interface;

    // 1. Load evaluation corpus JSON
    const corpus_file = std.Io.Dir.openFileAbsolute(io, corpus_json_path, .{ .mode = .read_only }) catch return error.SkipZigTest;
    defer corpus_file.close(io);
    const corpus_stat = try corpus_file.stat(io);
    const corpus_bytes = try gpa.alloc(u8, @intCast(corpus_stat.size));
    defer gpa.free(corpus_bytes);
    _ = try corpus_file.readPositionalAll(io, corpus_bytes, 0);
    const parsed_corpus = try std.json.parseFromSlice(CorpusJson, gpa, corpus_bytes, .{ .ignore_unknown_fields = true });
    defer parsed_corpus.deinit();

    const domain_names = [_][]const u8{ "rare_facts", "code", "prose" };
    const domain_texts = [_][]const u8{ parsed_corpus.value.rare_facts, parsed_corpus.value.code, parsed_corpus.value.prose };

    // 2. Load folded projection matrices
    const w_q4 = loadFloatBin(gpa, io, q4_wg_path, ple_dim * h_dim) catch return error.SkipZigTest;
    defer gpa.free(w_q4);
    const w_lc = loadFloatBin(gpa, io, lc_wg_path, lc_heads * lc_head_dim * h_dim) catch return error.SkipZigTest;
    defer gpa.free(w_lc);

    // 3. Open Qwen4 donor (tokenizer + 10.73 GiB PLE mmap)
    var diag1: weights.gguf.Diagnostic = .{};
    var q4_hdr = try weights.gguf.parseFile(gpa, io, .cwd(), qwen4_shard1_path, &diag1);
    defer q4_hdr.deinit();
    var q4_tok = try tokenizer.Tokenizer.fromGguf(gpa, &q4_hdr);
    defer q4_tok.deinit();
    const ple_cfg = try weights.ple.Config.fromHeader(&q4_hdr);
    var ple_tbl = try weights.ple.Table.openWithMode(gpa, io, .cwd(), qwen4_shard2_path, "per_layer_token_embd.weight", .mmap);
    defer ple_tbl.close(io);

    // 4. Open LongCat donor (tokenizer + 17.66 GiB 12-table Q4_K mmap)
    var diag2: weights.gguf.Diagnostic = .{};
    var lc_hdr = try weights.gguf.parseFile(gpa, io, .cwd(), longcat_gguf_path, &diag2);
    defer lc_hdr.deinit();
    var lc_tok = try tokenizer.Tokenizer.fromGguf(gpa, &lc_hdr);
    defer lc_tok.deinit();
    var lc_tbl = try LongCatNgramTables.open(io, longcat_gguf_path, &lc_hdr);
    defer lc_tbl.close(io);

    // 5. Load Muse-Glimmer-1.5-30B on GPU
    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.scoped(.glimmer).warn("ctx destroy: {t}", .{err});

    var gl_tok = try glimmer.GlimmerTokenizer.loadFromGgufPath(gpa, io, glimmer_gguf_path);
    defer gl_tok.deinit(gpa);

    var eng = try glimmer.GlimmerEngine.init(gpa, io, glimmer_gguf_path, .{
        .max_ctx = 4096,
        .initial_kv_cap = 4096,
        .kv_mode = .sealkv_q4_1,
        .host_token_embd = true,
        .max_batch_rows = 16,
        .vram_ceiling_bytes = vram_limit_mib * (1 << 20),
    });
    defer eng.deinit();

    const vocab_sz: usize = eng.cfg.vocab_size;
    const logits = try gpa.alloc(f32, vocab_sz);
    defer gpa.free(logits);
    const ple_vals = try gpa.alloc(f32, ple_dim);
    defer gpa.free(ple_vals);
    const delta_buf = try gpa.alloc(f32, h_dim);
    defer gpa.free(delta_buf);
    const emb_probe = try gpa.alloc(f32, h_dim);
    defer gpa.free(emb_probe);

    // Tokenize all 3 domains first to know total token count
    var dom_ids: [3][]u32 = undefined;
    var total_eval: usize = 0;
    for (0..3) |d| {
        dom_ids[d] = try gl_tok.encode(gpa, domain_texts[d], false);
        total_eval += dom_ids[d].len - 1;
    }
    defer for (dom_ids) |arr| gpa.free(arr);

    try out.print(
        "\n================================================================================\n" ++
            "  STATISTICAL ENGRAM GRAFT BENCHMARK ON MUSE-GLIMMER-1.5-30B (N = {d} tokens)\n" ++
            "  Domains: rare_facts={d}, code={d}, prose={d}\n" ++
            "================================================================================\n",
        .{ total_eval, dom_ids[0].len - 1, dom_ids[1].len - 1, dom_ids[2].len - 1 },
    );
    try out.flush();

    // 6. Precompute Base NLLs (alpha = 0) across all 3 domains
    const base_nll = try gpa.alloc(f64, total_eval);
    defer gpa.free(base_nll);
    var base_hits_dom = [3]usize{ 0, 0, 0 };
    var offset: usize = 0;
    for (0..3) |d| {
        eng.reset();
        eng.engram_delta = null;
        const ids = dom_ids[d];
        for (0..ids.len - 1) |pos| {
            const res = try eng.forwardDecode(ids[pos], @intCast(pos), null);
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(logits), res.logits_dev_ptr);
            const m = tokenNllAndTop1(logits, ids[pos + 1]);
            base_nll[offset + pos] = m.nll;
            if (m.top1) base_hits_dom[d] += 1;
        }
        offset += ids.len - 1;
    }

    // Print Base summary
    try out.print("\n[BASE (alpha=0.00)]\n", .{});
    offset = 0;
    var base_tot_sum: f64 = 0;
    var base_tot_hits: usize = 0;
    for (0..3) |d| {
        const n_d = dom_ids[d].len - 1;
        var s: f64 = 0;
        for (base_nll[offset..][0..n_d]) |v| s += v;
        base_tot_sum += s;
        base_tot_hits += base_hits_dom[d];
        const mean = s / @as(f64, @floatFromInt(n_d));
        try out.print(
            "  {s:10} (n={d:4}) | NLL={d:.4} | PPL={d:7.3} | Top-1={d:5.1}%\n",
            .{ domain_names[d], n_d, mean, @exp(mean), 100.0 * @as(f64, @floatFromInt(base_hits_dom[d])) / @as(f64, @floatFromInt(n_d)) },
        );
        offset += n_d;
    }
    const base_mean_all = base_tot_sum / @as(f64, @floatFromInt(total_eval));
    try out.print(
        "  ALL        (n={d:4}) | NLL={d:.4} | PPL={d:7.3} | Top-1={d:5.1}%\n",
        .{ total_eval, base_mean_all, @exp(base_mean_all), 100.0 * @as(f64, @floatFromInt(base_tot_hits)) / @as(f64, @floatFromInt(total_eval)) },
    );
    try out.flush();

    // 7. Helper to precompute a donor's TRUE & SHUFFLED vectors across all domains
    const q4_heads = ple_cfg.headCount();
    var q4_rows: [weights.ple.max_heads]u32 = @splat(0);
    var lc_rows: [lc_heads]u64 = @splat(0);

    var donors: [2]DonorBank = .{
        .{
            .name = "Qwen4-PLE (20.5B)",
            .true_deltas = try gpa.alloc(f32, total_eval * h_dim),
            .shuf_deltas = try gpa.alloc(f32, total_eval * h_dim),
            .true_raw_rms = try gpa.alloc(f32, total_eval),
            .shuf_raw_rms = try gpa.alloc(f32, total_eval),
        },
        .{
            .name = "LongCat-Engram (31.4B)",
            .true_deltas = try gpa.alloc(f32, total_eval * h_dim),
            .shuf_deltas = try gpa.alloc(f32, total_eval * h_dim),
            .true_raw_rms = try gpa.alloc(f32, total_eval),
            .shuf_raw_rms = try gpa.alloc(f32, total_eval),
        },
    };
    defer for (&donors) |*db| db.deinit(gpa);

    offset = 0;
    for (0..3) |d| {
        const ids = dom_ids[d];
        const n_d = ids.len - 1;
        for (0..n_d) |pos| {
            const gidx = offset + pos;
            const win_start: usize = if (pos >= 7) pos - 7 else 0;
            const suffix = try gl_tok.decode(gpa, ids[win_start .. pos + 1]);
            defer gpa.free(suffix);

            try eng.lookupEmbed(ids[pos], eng.cfg.normalize_tok_embeddings, emb_probe);
            const emb_rms = vecRms(emb_probe);

            // Donor 0: Qwen4-PLE
            const q_ids = try q4_tok.encode(gpa, suffix, false);
            defer gpa.free(q_ids);
            if (q_ids.len > 0) {
                ple_cfg.hashRows(q_ids, q_ids.len - 1, q4_rows[0..q4_heads]);
                try ple_tbl.gather(io, q4_rows[0..q4_heads], ple_vals);
                @memset(delta_buf, 0);
                matVecAdd(ple_vals, w_q4, delta_buf, ple_dim, h_dim);
                donors[0].true_raw_rms[gidx] = scaleToTargetRms(delta_buf, emb_rms);
                @memcpy(donors[0].true_deltas[gidx * h_dim ..][0..h_dim], delta_buf);

                for (0..q4_heads) |h| {
                    const off = ple_cfg.head_offsets[h];
                    const vsz = ple_cfg.head_vocab_sizes[h];
                    const rel = @as(u64, q4_rows[h]) - off;
                    q4_rows[h] = @intCast(off + (splitMix64(rel ^ (@as(u64, h) *% 0x9e3779b97f4a7c15)) % vsz));
                }
                try ple_tbl.gather(io, q4_rows[0..q4_heads], ple_vals);
                @memset(delta_buf, 0);
                matVecAdd(ple_vals, w_q4, delta_buf, ple_dim, h_dim);
                donors[0].shuf_raw_rms[gidx] = scaleToTargetRms(delta_buf, emb_rms);
                @memcpy(donors[0].shuf_deltas[gidx * h_dim ..][0..h_dim], delta_buf);
            } else {
                @memset(donors[0].true_deltas[gidx * h_dim ..][0..h_dim], 0);
                @memset(donors[0].shuf_deltas[gidx * h_dim ..][0..h_dim], 0);
                donors[0].true_raw_rms[gidx] = 0;
                donors[0].shuf_raw_rms[gidx] = 0;
            }

            // Donor 1: LongCat-Engram (31.4B, 12 heads)
            const l_ids = try lc_tok.encode(gpa, suffix, false);
            defer gpa.free(l_ids);
            if (l_ids.len > 0) {
                LongCatNgramTables.hashRows(l_ids, l_ids.len - 1, false, &lc_rows);
                lc_tbl.projectToken(&lc_rows, w_lc, delta_buf);
                donors[1].true_raw_rms[gidx] = scaleToTargetRms(delta_buf, emb_rms);
                @memcpy(donors[1].true_deltas[gidx * h_dim ..][0..h_dim], delta_buf);

                LongCatNgramTables.hashRows(l_ids, l_ids.len - 1, true, &lc_rows);
                lc_tbl.projectToken(&lc_rows, w_lc, delta_buf);
                donors[1].shuf_raw_rms[gidx] = scaleToTargetRms(delta_buf, emb_rms);
                @memcpy(donors[1].shuf_deltas[gidx * h_dim ..][0..h_dim], delta_buf);
            } else {
                @memset(donors[1].true_deltas[gidx * h_dim ..][0..h_dim], 0);
                @memset(donors[1].shuf_deltas[gidx * h_dim ..][0..h_dim], 0);
                donors[1].true_raw_rms[gidx] = 0;
                donors[1].shuf_raw_rms[gidx] = 0;
            }
        }
        offset += n_d;
    }

    // 8. Evaluate each donor across (ungated a=0.08, ungated a=0.15, sparse-top20% a=0.15)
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

    const skip_longcat = std.c.getenv("ENGRAM_QWEN4_ONLY") != null;
    const n_donors: usize = if (skip_longcat) 1 else donors.len;
    for (donors[0..n_donors]) |db| {
        try out.print("\n==================== DONOR: {s} ====================\n", .{db.name});
        for (configs) |cfg| {
            if (skip_longcat and cfg.sparse_frac == 1.0 and cfg.alpha > 0.10) continue;
            const thresh_true: f32 = if (cfg.sparse_frac < 1.0) try quantileThreshold(gpa, db.true_raw_rms, cfg.sparse_frac) else -1.0;
            const thresh_shuf: f32 = if (cfg.sparse_frac < 1.0) try quantileThreshold(gpa, db.shuf_raw_rms, cfg.sparse_frac) else -1.0;

            var true_hits_dom = [3]usize{ 0, 0, 0 };
            var shuf_hits_dom = [3]usize{ 0, 0, 0 };

            // Run TRUE_HASH then SHUFFLED_HASH
            for (0..2) |is_shuf| {
                offset = 0;
                for (0..3) |d| {
                    eng.reset();
                    const ids = dom_ids[d];
                    const n_d = ids.len - 1;
                    for (0..n_d) |pos| {
                        const gidx = offset + pos;
                        const rms_val = if (is_shuf == 0) db.true_raw_rms[gidx] else db.shuf_raw_rms[gidx];
                        const thresh = if (is_shuf == 0) thresh_true else thresh_shuf;
                        if (rms_val >= thresh) {
                            const src = if (is_shuf == 0)
                                db.true_deltas[gidx * h_dim ..][0..h_dim]
                            else
                                db.shuf_deltas[gidx * h_dim ..][0..h_dim];
                            for (delta_buf, src) |*dst_v, sv| dst_v.* = sv * cfg.alpha;
                            eng.engram_delta = delta_buf;
                        } else {
                            eng.engram_delta = null;
                        }
                        const res = try eng.forwardDecode(ids[pos], @intCast(pos), null);
                        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(logits), res.logits_dev_ptr);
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
            eng.engram_delta = null;

            try out.print("\n  [{s}]\n", .{cfg.tag});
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
                const t_mean = t_sum / @as(f64, @floatFromInt(n_d));
                const s_mean = s_sum / @as(f64, @floatFromInt(n_d));
                try out.print(
                    "    {s:10} | TRUE PPL={d:6.3} ({d:4.1}%) vs SHUF PPL={d:6.3} ({d:4.1}%) | " ++
                        "vsShuf dNLL={d:7.4} t={d:5.2} p={d:.4} ({d}W/{d}L) | vsBase dNLL={d:7.4} t={d:5.2} p={d:.4}\n",
                    .{
                        domain_names[d],
                        @exp(t_mean),
                        100.0 * @as(f64, @floatFromInt(true_hits_dom[d])) / @as(f64, @floatFromInt(n_d)),
                        @exp(s_mean),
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
            // Forensic Top-12 token rescues on sparse20 for Qwen4-PLE!
            if (skip_longcat and cfg.sparse_frac < 1.0) {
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
                    const prev_s = gl_tok.decode(gpa, &.{dom_ids[r.dom][r.pos]}) catch "?";
                    defer gpa.free(prev_s);
                    const tgt_s = gl_tok.decode(gpa, &.{dom_ids[r.dom][r.pos + 1]}) catch "?";
                    defer gpa.free(tgt_s);
                    try out.print("    dBase={d:6.3} dShuf={d:6.3} ({d:.2}->{d:.2}) [{s:10}] \"{s}\" -> \"{s}\"\n", .{ r.d_base, r.d_shuf, r.base_n, r.true_n, domain_names[r.dom], prev_s, tgt_s });
                }
                try out.flush();
            }
        }
    }
}
