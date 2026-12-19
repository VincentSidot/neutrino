//! GPU parity, latency, and zero-VRAM-leak test harness for native local RAG
//! (`Qwen3-Embedding-0.6B` & `Qwen3-Reranker-0.6B`, `#145`).

const std = @import("std");
const cuda = @import("cuda");
const rag = @import("rag");

const rag_kernel_image: [:0]const u8 = @embedFile("rag_kernel_image");

const embed_dir = "/home/vsidot/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3";
const rerank_dir = "/home/vsidot/.cache/huggingface/hub/models--Qwen--Qwen3-Reranker-0.6B/snapshots/e61197ed45024b0ed8a2d74b80b4d909f1255473";
const embed_ref_path = "/home/vsidot/.local/share/neutrino/ref/qwen3_rag/embed_ref.json";
const rerank_ref_path = "/home/vsidot/.local/share/neutrino/ref/qwen3_rag/rerank_ref.json";

fn readFileAlloc(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
    defer f.close(io);
    const st = try f.stat(io);
    const buf = try gpa.alloc(u8, @intCast(st.size));
    errdefer gpa.free(buf);
    const n = try f.readPositionalAll(io, buf, 0);
    if (n != buf.len) return error.UnexpectedEof;
    return buf;
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        dot += @as(f64, x) * @as(f64, y);
        na += @as(f64, x) * @as(f64, x);
        nb += @as(f64, y) * @as(f64, y);
    }
    if (na <= 0.0 or nb <= 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

test "Qwen3-Embedding-0.6B cosine parity >= 0.999, 64-chunk batch speed, and 0 MiB eviction" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const ref_bytes = readFileAlloc(gpa, io, embed_ref_path) catch return error.SkipZigTest;
    defer gpa.free(ref_bytes);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, ref_bytes, .{});
    defer parsed.deinit();
    const records = parsed.value.object.get("records").?.array.items;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch {};

    const mi0 = try cuda.memInfo();
    var eng = try rag.Qwen3RagEngine.open(gpa, io, embed_dir, rag_kernel_image);
    defer eng.deinit();

    // 1. At-rest check: 0 MiB VRAM before first call.
    try std.testing.expectEqual(@as(u64, 0), eng.residentVramBytes());
    const mi_rest = try cuda.memInfo();
    const rest_delta_mib = if (mi_rest.used() > mi0.used()) (mi_rest.used() - mi0.used()) >> 20 else 0;
    try std.testing.expect(rest_delta_mib <= 2);

    // Keep warm during parity + benchmark, then test full eviction to 0 MiB.
    eng.keep_warm_in_vram = true;

    // 2. Exact token-ID parity + end-to-end string parity vs PyTorch FP32 reference.
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ra = arena.allocator();

    const ref_seqs = try ra.alloc([]const u32, records.len);
    const texts = try ra.alloc([]const u8, records.len);
    const ref_vecs = try ra.alloc([]f32, records.len);
    for (records, 0..) |rec, i| {
        const obj = rec.object;
        texts[i] = obj.get("text").?.string;
        const tids_arr = obj.get("token_ids").?.array.items;
        const tids = try ra.alloc(u32, tids_arr.len);
        for (tids_arr, 0..) |v, j| tids[j] = @intCast(v.integer);
        ref_seqs[i] = tids;

        const emb_arr = obj.get("embedding").?.array.items;
        const vec = try ra.alloc(f32, emb_arr.len);
        for (emb_arr, 0..) |v, j| {
            vec[j] = switch (v) {
                .float => |f| @floatCast(f),
                .integer => |n| @floatFromInt(n),
                else => 0.0,
            };
        }
        ref_vecs[i] = vec;
    }

    // 2a. Exact token-ID batch parity.
    const tok_vecs = try eng.embedTokenSeqs(gpa, ref_seqs);
    defer gpa.free(tok_vecs);
    const dim: usize = eng.cfg.hidden_size;
    var min_cos_tok: f64 = 1.0;
    var sum_cos_tok: f64 = 0.0;
    for (0..records.len) |i| {
        const got = tok_vecs[i * dim ..][0..dim];
        const cos = cosineSim(got, ref_vecs[i]);
        min_cos_tok = @min(min_cos_tok, cos);
        sum_cos_tok += cos;
        std.debug.print("[rag-embed-tok] rec[{d}] cos={d:.6}\n", .{ i, cos });
        try std.testing.expect(cos >= 0.9985);
    }
    try std.testing.expect(sum_cos_tok / @as(f64, @floatFromInt(records.len)) >= 0.999);

    // 2b. End-to-end string tokenization + embedding parity.
    var str_res = try eng.embedTexts(gpa, texts, null);
    defer str_res.deinit(gpa);
    var min_cos_str: f64 = 1.0;
    var sum_cos_str: f64 = 0.0;
    for (0..records.len) |i| {
        const got = str_res.vectors[i * dim ..][0..dim];
        const cos = cosineSim(got, ref_vecs[i]);
        min_cos_str = @min(min_cos_str, cos);
        sum_cos_str += cos;
        std.debug.print("[rag-embed-str] rec[{d}] cos={d:.6}\n", .{ i, cos });
        try std.testing.expect(cos >= 0.9985);
    }
    try std.testing.expect(sum_cos_str / @as(f64, @floatFromInt(records.len)) >= 0.999);

    // 3. 64-chunk warm batch benchmark (realistic tau RAG indexing burst).
    var batch64: [64][]const u8 = undefined;
    for (0..64) |i| batch64[i] = texts[i % texts.len];
    var bench_warm = try eng.embedTexts(gpa, &batch64, null);
    bench_warm.deinit(gpa);
    var bench_res = try eng.embedTexts(gpa, &batch64, null);
    defer bench_res.deinit(gpa);
    const active_mib = eng.residentVramBytes() >> 20;
    std.debug.print(
        "[rag-embed-64] n=64 total_tokens={d} elapsed={d:.2} ms ({d:.1} tok/s) min_cos_tok={d:.6} min_cos_str={d:.6} vram={d} MiB\n",
        .{
            bench_res.total_tokens,
            bench_res.elapsed_ms,
            @as(f64, @floatFromInt(bench_res.total_tokens)) * 1000.0 / bench_res.elapsed_ms,
            min_cos_tok,
            min_cos_str,
            active_mib,
        },
    );

    // 4. Eviction check: 0.00 MiB resident VRAM after evictGpu().
    eng.evictGpu();
    try std.testing.expectEqual(@as(u64, 0), eng.residentVramBytes());
    const mi_after = try cuda.memInfo();
    const leak_mib = if (mi_after.used() > mi0.used()) (mi_after.used() - mi0.used()) >> 20 else 0;
    std.debug.print("[rag-embed-evict] before={d} MiB after={d} MiB delta={d} MiB\n", .{ mi0.used() >> 20, mi_after.used() >> 20, leak_mib });
    try std.testing.expect(leak_mib <= 4);
}

test "Qwen3-Reranker-0.6B score parity, exact ranking, and 0 MiB eviction" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const ref_bytes = readFileAlloc(gpa, io, rerank_ref_path) catch return error.SkipZigTest;
    defer gpa.free(ref_bytes);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, ref_bytes, .{});
    defer parsed.deinit();
    const records = parsed.value.object.get("records").?.array.items;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch {};

    const mi0 = try cuda.memInfo();
    var eng = try rag.Qwen3RagEngine.open(gpa, io, rerank_dir, rag_kernel_image);
    defer eng.deinit();
    eng.keep_warm_in_vram = true;

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ra = arena.allocator();

    const query = records[0].object.get("query").?.string;
    const instr = records[0].object.get("instruction").?.string;
    const docs = try ra.alloc([]const u8, records.len);
    const ref_seqs = try ra.alloc([]const u32, records.len);
    const ref_scores = try ra.alloc(f32, records.len);
    for (records, 0..) |rec, i| {
        const obj = rec.object;
        docs[i] = obj.get("document").?.string;
        ref_scores[i] = @floatCast(obj.get("score").?.float);
        const tids_arr = obj.get("token_ids").?.array.items;
        const tids = try ra.alloc(u32, tids_arr.len);
        for (tids_arr, 0..) |v, j| tids[j] = @intCast(v.integer);
        ref_seqs[i] = tids;
    }

    // 1. Exact token-ID parity.
    const tok_items = try eng.rerankTokenSeqs(gpa, ref_seqs);
    defer gpa.free(tok_items);
    for (tok_items, 0..) |it, i| {
        const err_abs = @abs(it.relevance_score - ref_scores[i]);
        std.debug.print(
            "[rag-rerank-tok] doc[{d}] got={d:.5} ref={d:.5} diff={d:.5} (yes={d:.3} no={d:.3})\n",
            .{ i, it.relevance_score, ref_scores[i], err_abs, it.logit_yes, it.logit_no },
        );
        try std.testing.expect(err_abs < 0.05);
    }

    // 2. End-to-end string rerank() parity + ranking check (doc 0 > doc 3 >> doc 2/1).
    var rr = try eng.rerank(gpa, query, docs, instr, null);
    defer rr.deinit(gpa);
    std.debug.print("[rag-rerank-str] elapsed={d:.2} ms total_tokens={d}\n", .{ rr.elapsed_ms, rr.total_tokens });
    for (rr.items) |it| {
        std.debug.print("  rank idx={d} score={d:.5} (ref={d:.5})\n", .{ it.index, it.relevance_score, ref_scores[it.index] });
        try std.testing.expect(@abs(it.relevance_score - ref_scores[it.index]) < 0.05);
    }
    try std.testing.expectEqual(@as(usize, 0), rr.items[0].index);
    try std.testing.expectEqual(@as(usize, 3), rr.items[1].index);
    try std.testing.expect(rr.items[0].relevance_score > 0.99);
    try std.testing.expect(rr.items[1].relevance_score > 0.80);
    try std.testing.expect(rr.items[2].relevance_score < 0.01);
    try std.testing.expect(rr.items[3].relevance_score < 0.01);

    // 3. Eviction check.
    eng.evictGpu();
    try std.testing.expectEqual(@as(u64, 0), eng.residentVramBytes());
    const mi_after = try cuda.memInfo();
    const leak_mib = if (mi_after.used() > mi0.used()) (mi_after.used() - mi0.used()) >> 20 else 0;
    try std.testing.expect(leak_mib <= 4);
}
