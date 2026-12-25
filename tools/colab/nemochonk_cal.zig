//! Standalone NemoChonk-Nano-95B MoE calibration capture CLI (`nemochonk-cal`).
//!
//! Built with `-Dcubin=false -Dtarget=x86_64-linux-gnu.2.35 -Doptimize=ReleaseFast`
//! so the embedded `sm_86` PTX JITs cleanly on Colab H100 (`sm_90`) / L4 (`sm_89`).
//!
//! Usage:
//!   nemochonk-cal <model_dir> <seqs_dir> <out_dir> [hot_budget_mib=50000] [n_seqs=16] [toks_per_seq=256]

const std = @import("std");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");

const n_moe: usize = 28;
const latent_dim: usize = 768;
const top_k: usize = 10;

fn readWholeFile(gpa: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) ![]u8 {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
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

/// Entry point: captures real latent MoE inputs `[28][N][768]` f16 + top-10 routing `[28][N][10]` u32.
pub fn main(init: std.process.Init) anyerror!void {
    const gpa = init.gpa;
    const io = init.io;

    var args_list: std.ArrayList([]const u8) = .empty;
    defer args_list.deinit(gpa);
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    while (args_it.next()) |arg| try args_list.append(gpa, arg);

    if (args_list.items.len < 4) {
        std.log.err("usage: nemochonk-cal <model_dir> <seqs_dir> <out_dir> [hot_budget_mib=50000] [n_seqs=16] [toks_per_seq=256]", .{});
        return error.InvalidArguments;
    }
    const model_dir = args_list.items[1];
    const seqs_dir = args_list.items[2];
    const out_dir = args_list.items[3];
    const hot_mib: u32 = if (args_list.items.len > 4) try std.fmt.parseInt(u32, args_list.items[4], 10) else 50_000;
    const n_seqs: usize = if (args_list.items.len > 5) try std.fmt.parseInt(usize, args_list.items[5], 10) else 16;
    const toks_per_seq: usize = if (args_list.items.len > 6) try std.fmt.parseInt(usize, args_list.items[6], 10) else 256;
    const total_tokens = n_seqs * toks_per_seq;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.warn("ctx.destroy failed: {}", .{err});

    const tekken_path = try std.Io.Dir.path.join(gpa, &.{ model_dir, "tekken.json" });
    defer gpa.free(tekken_path);
    var tok = try tokenizer.tekken.TekkenTokenizer.loadFile(gpa, io, tekken_path);
    defer tok.deinit();

    const seq_tokens = try gpa.alloc(u32, total_tokens);
    defer gpa.free(seq_tokens);
    for (0..n_seqs) |si| {
        const fname = try gpa.print("{s}/seq_{d:0>2}.txt", .{ seqs_dir, si });
        defer gpa.free(fname);
        const text = try readWholeFile(gpa, io, fname, 64 * 1024);
        defer gpa.free(text);
        const ids = try tok.encode(gpa, text, true);
        defer gpa.free(ids);
        if (ids.len < toks_per_seq) return error.CalibrationSourceTooShort;
        @memcpy(seq_tokens[si * toks_per_seq ..][0..toks_per_seq], ids[0..toks_per_seq]);
    }

    const t_load0 = std.Io.Clock.awake.now(io).nanoseconds;
    var eng = try nemochonk.NemoChonkEngine.init(gpa, io, model_dir, .{
        .max_ctx = @intCast(@max(@as(usize, 1024), toks_per_seq + 64)),
        .hot_expert_budget_mib = hot_mib,
        .cold_policy = .max,
        .enable_promotion = true,
        .async_promotion = false,
        .max_promote_per_token = 280,
    });
    defer eng.deinit();
    const t_load1 = std.Io.Clock.awake.now(io).nanoseconds;
    const mem = try cuda.memInfo();
    std.log.info(
        "nemochonk-cal loaded in {d:.2}s | VRAM={d}/{d} MiB | hot_slabs={d}/14336",
        .{
            @as(f64, @floatFromInt(t_load1 - t_load0)) / 1e9,
            (mem.total - mem.free) / (1024 * 1024),
            mem.total / (1024 * 1024),
            eng.num_slabs,
        },
    );

    const x_out = try gpa.alloc(f16, n_moe * total_tokens * latent_dim);
    defer gpa.free(x_out);
    const topk_out = try gpa.alloc(u32, n_moe * total_tokens * top_k);
    defer gpa.free(topk_out);

    var lat_buf: [n_moe][latent_dim]f32 = undefined;
    var cap: nemochonk.Capture = .{ .router_latent = &lat_buf };

    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    for (0..n_seqs) |si| {
        try eng.resetState();
        const ids = seq_tokens[si * toks_per_seq ..][0..toks_per_seq];
        for (0..toks_per_seq) |pos| {
            _ = try eng.stepToken(ids[pos], @intCast(pos), &cap);
            const g_tok = si * toks_per_seq + pos;
            for (0..n_moe) |slot| {
                const dst_x = x_out[(slot * total_tokens + g_tok) * latent_dim ..][0..latent_dim];
                for (0..latent_dim) |c| dst_x[c] = @floatCast(lat_buf[slot][c]);
                const dst_k = topk_out[(slot * total_tokens + g_tok) * top_k ..][0..top_k];
                @memcpy(dst_k, &cap.router_ids[slot]);
            }
        }
        const dt = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1e9;
        std.log.info("  seq {d:2}/{d} done ({d} tok, {d:.1} tok/s)", .{
            si + 1,
            n_seqs,
            (si + 1) * toks_per_seq,
            @as(f64, @floatFromInt((si + 1) * toks_per_seq)) / @max(dt, 1e-6),
        });
    }

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const x_path = try std.Io.Dir.path.join(gpa, &.{ out_dir, "nemochonk_cal_x.f16" });
    defer gpa.free(x_path);
    const k_path = try std.Io.Dir.path.join(gpa, &.{ out_dir, "nemochonk_cal_topk.u32" });
    defer gpa.free(k_path);
    {
        const fx = try std.Io.Dir.cwd().createFile(io, x_path, .{});
        defer fx.close(io);
        try fx.writePositionalAll(io, std.mem.sliceAsBytes(x_out), 0);
    }
    {
        const fk = try std.Io.Dir.cwd().createFile(io, k_path, .{});
        defer fk.close(io);
        try fk.writePositionalAll(io, std.mem.sliceAsBytes(topk_out), 0);
    }
    const tot_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - t0)) / 1e9;
    std.log.info("Captured NemoChonk calibration: {d} tokens x {d} MoE layers in {d:.1}s -> {s}", .{
        total_tokens, n_moe, tot_s, out_dir,
    });
}
