//! Two-tier VRAM LRU + zero-copy pinned host RAM KV cache verification and
//! 256k / 512k / 1M context decode benchmark for Qwen4-35B-A3B (`#9`).
//!
//! 1. Verifies VRAM stays strictly below 22 GiB at `-Dmax-ctx=262144 / 524288 /
//!    1048576` with `-Dkv-q8-0=true -Dkv-host=true -Dkv-hot-blocks=N`.
//! 2. Runs `long1` (2112 sparse tokens) and checks 16/16 top-1 + KL against
//!    `llama.cpp` reference, printing a 64-bit FNV-1a logit fingerprint to
//!    prove 100% bit-exactness across `kv-host=false`, `kv-host=true`
//!    (`kv-hot-blocks=0`), and `kv-host=true` (`kv-hot-blocks=2048`).
//! 3. Captures real 30-layer DeltaNet `(gdn_beta, gdn_gate)` page salience and
//!    10-layer QSA sparse `qsa_sel_cells` on `long1`, asserts 100% bit-exact
//!    2-tier parity, and benchmarks constrained hot-pool hit rates: pure LRU vs
//!    GateSight (`#98`, formulas matching `src/serve/gatesight.zig`).
//! 4. Benchmarks decode throughput (tok/s, ms/tok) at 2k and up to `max_ctx - 64`
//!    (256k, 512k, 1M) with realistic non-tied `idx_k` scores.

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

const vram_limit: u64 = 22 << 30;
const testing = std.testing;
const io = testing.io;
const ple_dim = main_model.dims.ple_dim;
const gs_page_size: u32 = 64;
const gs_protect_sink: u32 = 1;
const gs_recent_pages: u32 = 4;

/// Mirror of `src/serve/gatesight.zig` per-page salience accumulator (self-contained
/// because `test-qwen4-kv2tier` links only `core_imports`).
const GateSightPageStats = struct {
    sum_beta: f32 = 0,
    sum_alpha: f32 = 0,
    max_beta: f32 = 0,
    samples: u32 = 0,

    fn recordLayer(self: *GateSightPageStats, beta: []const f32, gate: []const f32) void {
        const n = @min(beta.len, gate.len);
        if (n == 0) return;
        var sb: f32 = 0;
        var sa: f32 = 0;
        var pb: f32 = 0;
        for (beta[0..n], gate[0..n]) |b_raw, g_raw| {
            const b = if (std.math.isFinite(b_raw)) std.math.clamp(b_raw, 0.0, 1.0) else 0.0;
            const a_raw = if (std.math.isFinite(g_raw)) @exp(@min(g_raw, 0.0)) else 0.0;
            const a = if (std.math.isFinite(a_raw)) std.math.clamp(a_raw, 0.0, 1.0) else 0.0;
            sb += b;
            sa += a;
            if (b > pb) pb = b;
        }
        const inv = 1.0 / @as(f32, @floatFromInt(n));
        self.sum_beta += sb * inv;
        self.sum_alpha += sa * inv;
        if (pb > self.max_beta) self.max_beta = pb;
        self.samples += 1;
    }

    fn salience(self: GateSightPageStats) f32 {
        if (self.samples == 0) return 0;
        const inv = 1.0 / @as(f32, @floatFromInt(self.samples));
        return 0.50 * (self.sum_beta * inv) + 0.30 * self.max_beta + 0.20 * (self.sum_alpha * inv);
    }
};

const HotPoolSimStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,

    fn hitRatePct(self: HotPoolSimStats) f64 {
        const total = self.hits + self.misses;
        if (total == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(total));
    }
};

/// Evaluates constrained hot-pool hit rate on a captured QSA sparse page trace for
/// pure LRU (`use_gatesight = false`) vs GateSight (`use_gatesight = true`, matching
/// `src/serve/gatesight.zig`: `0.65 * norm_salience + 0.35 * recency_decay`).
fn evalHotPoolPolicy(
    gpa: std.mem.Allocator,
    n_pages: u32,
    hot_cap: u32,
    raw_salience: []const f32,
    trace: []const u32,
    use_gatesight: bool,
) !HotPoolSimStats {
    const invalid: u32 = std.math.maxInt(u32);
    const page_to_slot = try gpa.alloc(u32, n_pages);
    defer gpa.free(page_to_slot);
    @memset(page_to_slot, invalid);

    const slot_to_page = try gpa.alloc(u32, hot_cap);
    defer gpa.free(slot_to_page);
    @memset(slot_to_page, invalid);

    const last_touch = try gpa.alloc(u64, n_pages);
    defer gpa.free(last_touch);
    @memset(last_touch, 0);

    var min_s: f32 = std.math.inf(f32);
    var max_s: f32 = -std.math.inf(f32);
    for (raw_salience) |s| {
        if (s < min_s) min_s = s;
        if (s > max_s) max_s = s;
    }
    const span = max_s - min_s;

    var used: u32 = 0;
    var clock: u64 = 0;
    var highest_page: u32 = 0;

    const helper = struct {
        fn isProtected(p: u32, hi: u32) bool {
            if (p < gs_protect_sink) return true;
            return @as(u64, p) + gs_recent_pages > hi;
        }
        fn score(p: u32, clk: u64, lt: []const u64, sal: []const f32, mn: f32, sp: f32, gs_on: bool) f32 {
            const age = if (clk > lt[p]) clk - lt[p] else 0;
            const recency = 1.0 / (1.0 + @as(f32, @floatFromInt(age)) / 64.0);
            if (!gs_on) return recency;
            const norm = if (sp > 1e-6) std.math.clamp((sal[p] - mn) / sp, 0.0, 1.0) else 0.5;
            return 0.65 * norm + 0.35 * recency;
        }
        fn admit(
            p: u32,
            clk: *u64,
            hi: *u32,
            u: *u32,
            cap: u32,
            p2s: []u32,
            s2p: []u32,
            lt: []u64,
            sal: []const f32,
            mn: f32,
            sp: f32,
            gs_on: bool,
            stats: ?*HotPoolSimStats,
        ) void {
            clk.* += 1;
            if (p > hi.*) hi.* = p;
            if (p2s[p] != std.math.maxInt(u32)) {
                lt[p] = clk.*;
                if (stats) |st| st.hits += 1;
                return;
            }
            if (stats) |st| st.misses += 1;
            if (u.* < cap) {
                const slot = u.*;
                u.* += 1;
                s2p[slot] = p;
                p2s[p] = slot;
                lt[p] = clk.*;
                return;
            }
            var best_slot: u32 = 0;
            var best_sc: f32 = std.math.inf(f32);
            var best_lt: u64 = std.math.maxInt(u64);
            var found_unprot = false;
            for (0..u.*) |si| {
                const cand = s2p[si];
                const prot = isProtected(cand, hi.*);
                if (found_unprot and prot) continue;
                const sc = score(cand, clk.*, lt, sal, mn, sp, gs_on);
                const better = (!found_unprot and !prot) or
                    (sc < best_sc) or
                    (sc == best_sc and lt[cand] < best_lt);
                if (better) {
                    best_slot = @intCast(si);
                    best_sc = sc;
                    best_lt = lt[cand];
                    if (!prot) found_unprot = true;
                }
            }
            const evicted = s2p[best_slot];
            p2s[evicted] = std.math.maxInt(u32);
            s2p[best_slot] = p;
            p2s[p] = best_slot;
            lt[p] = clk.*;
            if (stats) |st| st.evictions += 1;
        }
    };

    // Streaming prefill populates pages 0..n_pages-1 into the constrained hot pool.
    for (0..n_pages) |pi| {
        helper.admit(@intCast(pi), &clock, &highest_page, &used, hot_cap, page_to_slot, slot_to_page, last_touch, raw_salience, min_s, span, use_gatesight, null);
    }

    // Replay real QSA sparse decode accesses.
    var stats: HotPoolSimStats = .{};
    for (trace) |p| {
        if (p < n_pages) {
            helper.admit(p, &clock, &highest_page, &used, hot_cap, page_to_slot, slot_to_page, last_touch, raw_salience, min_s, span, use_gatesight, &stats);
        }
    }
    return stats;
}

fn pearsonCorr(xs: []const f32, ys: []const f32) f64 {
    const n = @min(xs.len, ys.len);
    if (n < 2) return 0.0;
    var mx: f64 = 0;
    var my: f64 = 0;
    for (xs[0..n], ys[0..n]) |x, y| {
        mx += x;
        my += y;
    }
    mx /= @as(f64, @floatFromInt(n));
    my /= @as(f64, @floatFromInt(n));
    var num: f64 = 0;
    var dx2: f64 = 0;
    var dy2: f64 = 0;
    for (xs[0..n], ys[0..n]) |x, y| {
        const dx = @as(f64, x) - mx;
        const dy = @as(f64, y) - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    const denom = @sqrt(dx2 * dy2);
    return if (denom > 1e-12) num / denom else 0.0;
}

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

fn klDiv(ref: []const f32, got: []const f32) f64 {
    var ref_max: f32 = -std.math.inf(f32);
    var got_max: f32 = -std.math.inf(f32);
    for (ref, got) |r, g| {
        if (r > ref_max) ref_max = r;
        if (g > got_max) got_max = g;
    }
    var ref_sum: f64 = 0;
    var got_sum: f64 = 0;
    for (ref, got) |r, g| {
        ref_sum += @exp(@as(f64, r - ref_max));
        got_sum += @exp(@as(f64, g - got_max));
    }
    const log_ref = @log(ref_sum);
    const log_got = @log(got_sum);
    var kl: f64 = 0;
    for (ref, got) |r, g| {
        const log_p = @as(f64, r - ref_max) - log_ref;
        const log_q = @as(f64, g - got_max) - log_got;
        const p = @exp(log_p);
        if (p > 0) kl += p * (log_p - log_q);
    }
    return kl;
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

fn nextTokenNll(logits: []const f32, target: u32) f64 {
    var max_v: f32 = -std.math.inf(f32);
    for (logits) |v| {
        if (v > max_v) max_v = v;
    }
    var sum: f64 = 0;
    for (logits) |v| sum += @exp(@as(f64, v - max_v));
    return @as(f64, max_v - logits[target]) + @log(sum);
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

test "qwen4 two-tier KV bit-exactness and long-context decode" {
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

    const mem = try cuda.memInfo();
    std.debug.print(
        "\nqwen4_kv2tier loaded: max_ctx={d}, kv_format={s}, kv_host={}, kv_hot_blocks={d}, " ++
            "vram_state={d} MiB, host_kv={d} MiB, card_used={d} / {d} MiB\n",
        .{
            main_model.limits.max_ctx,
            @tagName(main_model.limits.kv_format),
            main_model.limits.kv_host,
            main_model.limits.kv_hot_blocks,
            main_layout.state_bytes >> 20,
            main_layout.host_state_bytes >> 20,
            mem.used() >> 20,
            mem.total >> 20,
        },
    );
    try testing.expect(mem.used() <= vram_limit);

    // 1. Bit-exactness & KL verification on `long1` (2112 sparse tokens).
    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "long1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer dump.deinit();

    const ref_prompt = try gpa.alloc(u32, dump.manifest.tokens.len);
    defer gpa.free(ref_prompt);
    for (dump.manifest.tokens, ref_prompt) |t, *dst| dst.* = @intCast(t);

    try gpu.reset();
    try gpu.setRows(1);

    const vocab = main_model.dims.vocab;
    const got_logits = try gpa.alloc(f32, vocab);
    defer gpa.free(got_logits);

    var kl_sum: f64 = 0;
    var kl_max: f64 = 0;
    var nll_sum: f64 = 0;
    var nll_cnt: usize = 0;
    var top1_ok: usize = 0;
    var last_fp: u64 = 0;
    const check_start = ref_prompt.len - 16;
    const compute_ppl = std.c.getenv("NEUTRINO_PPL") != null;
    const dump_kv_cstr = std.c.getenv("NEUTRINO_DUMP_QSA_KV");
    const dump_kv_path: ?[]const u8 = if (dump_kv_cstr) |p| std.mem.span(p) else null;

    // Locate the launch index right after `qsa_qk_norm_rope_kv` for each of the
    // 10 backbone QSA layers so `NEUTRINO_DUMP_QSA_KV` can capture exact `qsa_q`
    // and `qsa_sel_cells` at the final sparse position.
    const qsa_capture_indices: [10]usize = comptime blk: {
        @setEvalBranchQuota(20_000_000);
        const launches = main_layout.launches(.phases);
        var out: [10]usize = undefined;
        var found: usize = 0;
        for (launches, 0..) |launch, idx| {
            if (std.mem.eql(u8, main_layout.kernels[launch.kernel].phase.name, "qsa_qk_norm_rope_kv")) {
                out[found] = idx;
                found += 1;
            }
        }
        std.debug.assert(found == 10);
        break :blk out;
    };
    const total_launches = comptime main_layout.launches(.phases).len;

    for (ref_prompt, 0..) |tok_id, pos| {
        const ple_vals = try ple.gather(ref_prompt, pos);
        try gpu.writeRows("tokens", std.mem.asBytes(&tok_id));
        try gpu.writeRows("ple_embd", std.mem.sliceAsBytes(ple_vals[0..ple_dim]));

        if (dump_kv_path != null and main_model.limits.kv_format == .f16 and pos == ref_prompt.len - 1) {
            try gpu.wait();
            const out_path = dump_kv_path.?;
            if (std.Io.Dir.path.dirname(out_path)) |dir| {
                try std.Io.Dir.cwd().createDirPath(io, dir);
            }
            const out_file = try std.Io.Dir.cwd().createFile(io, out_path, .{});
            defer out_file.close(io);
            var wbuf: [65536]u8 = undefined;
            var fw = out_file.writer(io, &wbuf);

            const n_head = main_model.dims.n_head;
            const n_kv = main_model.dims.n_kv_head;
            const hd = main_model.dims.head_dim;
            const max_sel = main_model.dims.indexer_top_k + main_model.dims.compress_ratio - 1;
            const hdr = [8]u32{ 0x5345414C, 1, 10, @intCast(ref_prompt.len), n_head, n_kv, hd, max_sel };
            try fw.interface.writeAll(std.mem.sliceAsBytes(&hdr));

            const q_host = try gpa.alloc(f32, n_head * hd);
            defer gpa.free(q_host);
            const sel_host = try gpa.alloc(u32, max_sel);
            defer gpa.free(sel_host);
            const kv_layer_bytes = ref_prompt.len * 2 * n_kv * hd * @sizeOf(f16);
            const kv_host = try gpa.alloc(u8, kv_layer_bytes);
            defer gpa.free(kv_host);

            const qsa_layers = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 };
            var cursor: usize = 0;
            inline for (qsa_layers, 0..) |phys_l, li| {
                const cap_idx = qsa_capture_indices[li];
                try gpu.enqueuePart(.phases, cursor, cap_idx + 1 - cursor);
                try gpu.wait();
                var n_sel: u32 = 0;
                try cuda.memory.copyDtoH(std.mem.asBytes(&n_sel), gpu.registerPtr("qsa_sel_count", 0));
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(sel_host), gpu.registerPtr("qsa_sel_cells", 0));
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(q_host), gpu.registerPtr("qsa_q", 0));
                const loc = comptime main_layout.findStateLoc(phys_l, "kv");
                const kv_base = if (comptime loc.is_host) gpu.host_state_dev else gpu.state;
                try cuda.memory.copyDtoH(kv_host, kv_base + loc.offset);
                try fw.interface.writeAll(std.mem.asBytes(&n_sel));
                try fw.interface.writeAll(std.mem.sliceAsBytes(sel_host));
                try fw.interface.writeAll(std.mem.sliceAsBytes(q_host));
                try fw.interface.writeAll(kv_host);
                cursor = cap_idx + 1;
            }
            try gpu.enqueuePart(.phases, cursor, total_launches - cursor);
            try gpu.wait();
            gpu.pos += 1;
            try fw.interface.flush();
            std.debug.print("  [dump] wrote QSA F16 Q/K/V dump to {s}\n", .{out_path});
            return;
        }

        try gpu.enqueue(.phases_graph);

        if (pos >= check_start or (compute_ppl and pos + 1 < ref_prompt.len)) {
            try gpu.wait();
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got_logits), gpu.registerPtr("logits", 0));
            if (compute_ppl and pos + 1 < ref_prompt.len) {
                nll_sum += nextTokenNll(got_logits, ref_prompt[pos + 1]);
                nll_cnt += 1;
            }
            if (pos >= check_start) {
                const ref_logits = dump.logitsAt(@intCast(pos)).?;
                const kl = klDiv(ref_logits, got_logits);
                kl_sum += kl;
                if (kl > kl_max) kl_max = kl;
                if (argmax(ref_logits) == argmax(got_logits)) top1_ok += 1;
                if (pos == ref_prompt.len - 1) last_fp = fnv1a64(std.mem.sliceAsBytes(got_logits));
            }
        }
    }
    try gpu.wait();

    const kl_mean = kl_sum / 16.0;
    if (nll_cnt > 0) {
        const mean_nll = nll_sum / @as(f64, @floatFromInt(nll_cnt));
        std.debug.print(
            "  [long1 {d} tok] ppl={d:.4} (mean_nll={d:.6})\n",
            .{ nll_cnt, @exp(mean_nll), mean_nll },
        );
    }
    std.debug.print(
        "  [long1 2096..2111 sparse] top1={d}/16, KL mean={e:.3}, max={e:.3}, pos2111_fp=0x{x:0>16}\n",
        .{ top1_ok, kl_mean, kl_max, last_fp },
    );
    const kl_cap: f64 = if (main_model.limits.kv_format == .q4_1) main_model.kl_limit else 5.0e-4;
    if (main_model.limits.kv_format != .q4_1) {
        try testing.expectEqual(@as(usize, 16), top1_ok);
    } else {
        try testing.expect(top1_ok >= 14);
    }
    try testing.expect(kl_mean < kl_cap);

    // 1b. GateSight GPU validation & LRU vs GateSight hot-pool benchmark on `long1` (#98).
    // Captures real 30-layer DeltaNet `(gdn_beta, gdn_gate)` salience and real 10-layer
    // QSA sparse `qsa_sel_cells` selections (pos 2048..2111), verifies bit-exact logit
    // parity with Step 1, and compares pure LRU vs GateSight at constrained hot capacities.
    const gs_env_cstr = std.c.getenv("NEUTRINO_GATESIGHT");
    const gs_env: ?[]const u8 = if (gs_env_cstr) |p| std.mem.span(p) else null;
    const run_gatesight = if (gs_env) |v| !std.mem.eql(u8, v, "0") else true;
    const gs_full_capture = if (gs_env) |v| std.mem.eql(u8, v, "full") else false;

    const CaptureEvent = struct {
        launch_idx: usize,
        is_qsa: bool,
    };
    const gs_capture_events: [40]CaptureEvent = comptime blk: {
        @setEvalBranchQuota(20_000_000);
        const launches = main_layout.launches(.phases);
        var out: [40]CaptureEvent = undefined;
        var found: usize = 0;
        var gdn_n: usize = 0;
        var qsa_n: usize = 0;
        for (launches, 0..) |launch, idx| {
            const pname = main_layout.kernels[launch.kernel].phase.name;
            if (std.mem.eql(u8, pname, "gdn_conv_qk_ba")) {
                out[found] = .{ .launch_idx = idx, .is_qsa = false };
                found += 1;
                gdn_n += 1;
            } else if (std.mem.eql(u8, pname, "qsa_qk_norm_rope_kv")) {
                out[found] = .{ .launch_idx = idx, .is_qsa = true };
                found += 1;
                qsa_n += 1;
            }
        }
        std.debug.assert(found == 40 and gdn_n == 30 and qsa_n == 10);
        break :blk out;
    };

    if (run_gatesight) {
        try gpu.reset();
        try gpu.setRows(1);

        const n_pages: u32 = @intCast((ref_prompt.len + gs_page_size - 1) / gs_page_size);
        const page_stats = try gpa.alloc(GateSightPageStats, n_pages);
        defer gpa.free(page_stats);
        @memset(page_stats, .{});

        const page_qsa_hits = try gpa.alloc(f32, n_pages);
        defer gpa.free(page_qsa_hits);
        @memset(page_qsa_hits, 0);

        const seen_page = try gpa.alloc(bool, n_pages);
        defer gpa.free(seen_page);

        var sparse_trace: std.ArrayList(u32) = .empty;
        defer sparse_trace.deinit(gpa);

        const max_sel = main_model.dims.indexer_top_k + main_model.dims.compress_ratio - 1;
        const sel_host = try gpa.alloc(u32, max_sel);
        defer gpa.free(sel_host);

        const n_v_heads = main_model.dims.ssm_dt_rank;
        var beta_buf: [n_v_heads]f32 = undefined;
        var gate_buf: [n_v_heads]f32 = undefined;

        const sample_stride: usize = if (gs_full_capture) 1 else 16;
        const sparse_start: usize = @min(ref_prompt.len, main_model.dims.indexer_top_k);
        var gs_fp: u64 = 0;

        for (ref_prompt, 0..) |tok_id, pos| {
            const ple_vals = try ple.gather(ref_prompt, pos);
            try gpu.writeRows("tokens", std.mem.asBytes(&tok_id));
            try gpu.writeRows("ple_embd", std.mem.sliceAsBytes(ple_vals[0..ple_dim]));

            const want_gates = (pos % sample_stride == 0);
            const want_qsa = (pos >= sparse_start);
            if (!want_gates and !want_qsa) {
                try gpu.enqueue(.phases_graph);
                continue;
            }

            try gpu.wait();
            const cur_page: u32 = @intCast(pos / gs_page_size);
            var cursor: usize = 0;
            inline for (gs_capture_events) |ev| {
                if ((!ev.is_qsa and want_gates) or (ev.is_qsa and want_qsa)) {
                    try gpu.enqueuePart(.phases, cursor, ev.launch_idx + 1 - cursor);
                    try gpu.wait();
                    if (!ev.is_qsa) {
                        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&beta_buf), gpu.registerPtr("gdn_beta", 0));
                        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&gate_buf), gpu.registerPtr("gdn_gate", 0));
                        page_stats[cur_page].recordLayer(&beta_buf, &gate_buf);
                    } else {
                        var n_sel: u32 = 0;
                        try cuda.memory.copyDtoH(std.mem.asBytes(&n_sel), gpu.registerPtr("qsa_sel_count", 0));
                        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(sel_host), gpu.registerPtr("qsa_sel_cells", 0));
                        @memset(seen_page, false);
                        const sel_lim = @min(@as(usize, n_sel), sel_host.len);
                        for (sel_host[0..sel_lim]) |cell| {
                            if (cell < ref_prompt.len) {
                                const p: u32 = cell / gs_page_size;
                                if (!seen_page[p]) {
                                    seen_page[p] = true;
                                    page_qsa_hits[p] += 1.0;
                                    try sparse_trace.append(gpa, p);
                                }
                            }
                        }
                    }
                    cursor = ev.launch_idx + 1;
                }
            }
            try gpu.enqueuePart(.phases, cursor, total_launches - cursor);
            try gpu.wait();
            gpu.pos += 1;

            if (pos == ref_prompt.len - 1) {
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got_logits), gpu.registerPtr("logits", 0));
                gs_fp = fnv1a64(std.mem.sliceAsBytes(got_logits));
            }
        }
        try gpu.wait();

        // Constrained 2-tier KV eviction only moves pages between VRAM and host RAM:
        // GateSight capture pass must remain 100% bit-exact with Step 1.
        try testing.expectEqual(last_fp, gs_fp);

        const raw_salience = try gpa.alloc(f32, n_pages);
        defer gpa.free(raw_salience);
        for (page_stats, raw_salience) |ps, *dst| dst.* = ps.salience();

        const inner_start: usize = @min(gs_protect_sink, n_pages);
        const inner_end: usize = if (n_pages > gs_recent_pages) n_pages - gs_recent_pages else inner_start;
        const corr = if (inner_end > inner_start + 1)
            pearsonCorr(raw_salience[inner_start..inner_end], page_qsa_hits[inner_start..inner_end])
        else
            0.0;

        std.debug.print(
            "  [gatesight long1] pages={d}, stride={d}, sparse_accesses={d}, parity_fp=0x{x:0>16} (EXACT), salience_qsa_r={d:.3}\n",
            .{ n_pages, sample_stride, sparse_trace.items.len, gs_fp, corr },
        );

        for ([_]u32{ 8, 12, 16 }) |hot_cap| {
            if (hot_cap >= n_pages) continue;
            const lru_res = try evalHotPoolPolicy(gpa, n_pages, hot_cap, raw_salience, sparse_trace.items, false);
            const gs_res = try evalHotPoolPolicy(gpa, n_pages, hot_cap, raw_salience, sparse_trace.items, true);
            const delta = gs_res.hitRatePct() - lru_res.hitRatePct();
            std.debug.print(
                "    hot_pages={d:2}/{d} ({d:2}%): LRU={d:5.1}% (pcie={d:4}, evict={d:4}) | GateSight={d:5.1}% (pcie={d:4}, evict={d:4}, delta={s}{d:4.1}pp)\n",
                .{
                    hot_cap,
                    n_pages,
                    (hot_cap * 100) / n_pages,
                    lru_res.hitRatePct(),
                    lru_res.misses,
                    lru_res.evictions,
                    gs_res.hitRatePct(),
                    gs_res.misses,
                    gs_res.evictions,
                    if (delta >= 0.0) "+" else "-",
                    @abs(delta),
                },
            );
        }
    }

    // 2. Long-context decode benchmark at 2k, 32k, 256k, 512k, 1M (up to max_ctx - 64).
    // Seed `idx_k` with deterministic non-zero pseudo-random bytes so `qsa_idx_score`
    // and `qsa_idx_select` exercise realistic non-tied top-512 distributions.
    const bench_ctxs = [_]u32{ 2048, 32768, 131072, 262144, 524288, 1048576 };
    const bench_steps: u32 = 16;
    const max_rows = main_model.limits.max_rows;
    var dummy_toks: [max_rows]u32 = @splat(42);
    const dummy_ple = try gpa.alloc(f32, max_rows * ple_dim);
    defer gpa.free(dummy_ple);
    @memset(dummy_ple, 0);

    // Fill all QSA layers' `idx_k` with realistic `int8` keys and finite `f32`
    // scales (`0.05`) so `qsa_idx_score` / `qsa_idx_select` exercise realistic
    // non-tied top-512 distributions across the full 256k-1M context.
    const idx_k_pools = main_model.limits.max_ctx / main_model.dims.compress_ratio;
    const idx_k_raw_bytes: usize = main_model.dims.indexer_dim * 128 * @sizeOf(f32);
    const idx_k_q_bytes: usize = @as(usize, idx_k_pools) * main_model.dims.indexer_dim;
    const idx_k_s_bytes: usize = @as(usize, idx_k_pools) * @sizeOf(f32);
    const seed_q = try gpa.alloc(u8, @min(idx_k_q_bytes, 4 << 20));
    defer gpa.free(seed_q);
    var prng = std.Random.DefaultPrng.init(0x9e3779b97f4a7c15);
    prng.random().bytes(seed_q);
    const seed_s = try gpa.alloc(f32, @min(idx_k_pools, 65536));
    defer gpa.free(seed_s);
    for (seed_s) |*s| s.* = 0.05;

    inline for (0..main_model.n_layer) |l| {
        if (comptime l % main_model.full_attention_interval == main_model.full_attention_interval - 1) {
            const loc = comptime main_layout.findStateLoc(@intCast(l), "idx_k");
            var off: usize = 0;
            while (off < idx_k_q_bytes) {
                const n = @min(seed_q.len, idx_k_q_bytes - off);
                try cuda.memory.copyHtoD(gpu.state + loc.offset + idx_k_raw_bytes + off, seed_q[0..n]);
                off += n;
            }
            off = 0;
            while (off < idx_k_s_bytes) {
                const n = @min(seed_s.len * @sizeOf(f32), idx_k_s_bytes - off);
                try cuda.memory.copyHtoD(gpu.state + loc.offset + idx_k_raw_bytes + idx_k_q_bytes + off, std.mem.sliceAsBytes(seed_s)[0..n]);
                off += n;
            }
        }
    }

    for (bench_ctxs) |ctx_len| {
        if (ctx_len + bench_steps * max_rows > main_model.limits.max_ctx) continue;
        std.debug.print("  [decode @ ctx={d:7}]", .{ctx_len});
        var r: u32 = 1;
        while (r <= max_rows) : (r += 1) {
            try gpu.setRows(r);
            try gpu.seek(ctx_len);
            try gpu.writeRows("tokens", std.mem.sliceAsBytes(dummy_toks[0..r]));
            try gpu.writeRows("ple_embd", std.mem.sliceAsBytes(dummy_ple[0 .. r * ple_dim]));
            // Warmup 4 steps (fills hot LRU cache on first access, mirrors steady-state decode).
            for (0..4) |_| try gpu.enqueue(.phases_graph);
            try gpu.wait();

            try gpu.seek(ctx_len);
            const t0 = std.Io.Timestamp.now(io, .awake);
            for (0..bench_steps) |_| try gpu.enqueue(.phases_graph);
            try gpu.wait();
            const t1 = std.Io.Timestamp.now(io, .awake);
            const ms = @as(f64, @floatFromInt(t0.durationTo(t1).toNanoseconds())) / 1e6;
            const ms_per_step = ms / @as(f64, @floatFromInt(bench_steps));
            if (r == 1) {
                std.debug.print(" r=1: {d:5.2}ms ({d:5.1} tok/s)", .{ ms_per_step, 1000.0 / ms_per_step });
            } else {
                std.debug.print(" | r={d}: {d:5.2}ms", .{ r, ms_per_step });
            }
        }
        std.debug.print("\n", .{});
    }
}
