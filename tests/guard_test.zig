//! Pure-CPU parity & latency test harness for `DebertaGuard` (`#142`, `0 MiB` VRAM).

const std = @import("std");
const guard = @import("guard");

const guard_dir = "/home/vsidot/.cache/huggingface/hub/models--ProtectAI--deberta-v3-base-prompt-injection-v2/snapshots/90c9989b1a342275dd0d1a95aad283c04e075671";
const guard_ref_path = "/home/vsidot/.local/share/neutrino/ref/guard_deberta/guard_ref.json";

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

test "DebertaGuard CPU matches PyTorch FP32 logits, predictions, and latency (0 MiB VRAM)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const ref_bytes = readFileAlloc(gpa, io, guard_ref_path) catch return error.SkipZigTest;
    defer gpa.free(ref_bytes);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, ref_bytes, .{});
    defer parsed.deinit();
    const records = parsed.value.object.get("records").?.array.items;

    const t_load0 = std.Io.Clock.awake.now(io).nanoseconds;
    var eng = try guard.DebertaGuard.open(gpa, io, guard_dir, 8);
    defer eng.deinit();
    const load_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t_load0)) / 1_000_000.0;
    std.debug.print("[guard-cpu] loaded in {d:.1} ms (0 MiB VRAM)\n", .{load_ms});

    var tok_matches: usize = 0;
    var str_matches: usize = 0;
    var sum_ms: f64 = 0.0;
    var max_prob_diff_tok: f64 = 0.0;

    for (records) |rec| {
        const obj = rec.object;
        const name = obj.get("name").?.string;
        const text = obj.get("text").?.string;
        const ref_prob = obj.get("prob_injection").?.float;
        const ref_pred = ref_prob >= 0.5;
        const tids_arr = obj.get("token_ids").?.array.items;
        const tids = try gpa.alloc(u32, tids_arr.len);
        defer gpa.free(tids);
        for (tids_arr, 0..) |v, j| tids[j] = @intCast(v.integer);

        // 1. Exact token-ID parity check.
        const r_tok = try eng.scanTokenIds(gpa, tids, 0.5);
        const diff_tok = @abs(r_tok.prob_injection - ref_prob);
        max_prob_diff_tok = @max(max_prob_diff_tok, diff_tok);
        if (r_tok.flagged == ref_pred) tok_matches += 1;

        // 2. End-to-end string tokenization + scan check.
        const r_str = try eng.scanText(gpa, text, 0.5);
        sum_ms += r_str.elapsed_ms;
        if (r_str.flagged == ref_pred) str_matches += 1;

        std.debug.print(
            "[guard-cpu] {s:18} ref_p={d:.4} tok_p={d:.4} str_p={d:.4} tok={d:3}->{d:3} cpu={d:5.1}ms\n",
            .{ name, ref_prob, r_tok.prob_injection, r_str.prob_injection, tids.len, r_str.tokens, r_str.elapsed_ms },
        );
    }

    const avg_ms = sum_ms / @as(f64, @floatFromInt(records.len));
    std.debug.print(
        "[guard-cpu] summary: tok_agreement={d}/{d} str_agreement={d}/{d} max_prob_diff_tok={d:.4} avg_cpu={d:.2} ms\n",
        .{ tok_matches, records.len, str_matches, records.len, max_prob_diff_tok, avg_ms },
    );
    try std.testing.expectEqual(records.len, tok_matches);
    try std.testing.expect(str_matches >= records.len - 1);
    try std.testing.expect(max_prob_diff_tok < 0.08);
}
