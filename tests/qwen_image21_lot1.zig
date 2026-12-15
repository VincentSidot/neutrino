//! GPU parity & speed validation for `src/image_gen/` Lot 1 (`#83`):
//! - `convrot256QuantI8` + `convrotGemmInt8Imma` vs ComfyUI `comfy_kitchen` on
//!   real `qwen_image_2.1_turbo_int8_convrot.safetensors` block-0 weights.
//! - `flashAttnInt8Imma128` (both `Q@K^T` and `P@V` on `IMMA.16832`) vs FP32 SDPA
//!   and `comfy_kitchen.int8_attention` (`d_head = 128`).

const std = @import("std");
const cuda = @import("cuda");
const image_gen = @import("image_gen");

const kernel_image: [:0]const u8 = @embedFile("image_gen_kernel_image");
const ref_dir = "zig-out/ref_image21/lot1";

fn readFileAll(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const len: usize = @intCast(try file.length(io));
    const buf = try gpa.alloc(u8, len);
    errdefer gpa.free(buf);
    _ = try file.readPositionalAll(io, buf, 0);
    return buf;
}

fn cosine(a: []const f32, b: []const f32) struct { cos: f64, mae: f64, max_err: f64 } {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var sum_abs: f64 = 0;
    var max_err: f64 = 0;
    for (a, b) |x, y| {
        const fx: f64 = x;
        const fy: f64 = y;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
        const d = @abs(fx - fy);
        sum_abs += d;
        if (d > max_err) max_err = d;
    }
    return .{
        .cos = dot / (@sqrt(na) * @sqrt(nb)),
        .mae = sum_abs / @as(f64, @floatFromInt(a.len)),
        .max_err = max_err,
    };
}

test "Lot 1: ConvRot-256 IMMA.16832 and pure INT8 FlashAttention match ComfyUI" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    try cuda.init();
    const dev = try cuda.Device.get(0);
    const ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch {};

    var fns = try image_gen.KernelFns.load(kernel_image);
    defer fns.unload();

    // -------------------------------------------------------------------------
    // 1. ConvRot-256 + rowwise INT8 quant + IMMA.16832 GEMM vs ComfyUI golden
    // -------------------------------------------------------------------------
    {
        const n_rows: u32 = 128;
        const m_cols: u32 = 256;
        const k_dim: u32 = 4096;

        const x_bytes = try readFileAll(gpa, io, ref_dir ++ "/x_f32.bin");
        defer gpa.free(x_bytes);
        const x_rot_ref_bytes = try readFileAll(gpa, io, ref_dir ++ "/x_rot_f32.bin");
        defer gpa.free(x_rot_ref_bytes);
        const wq_bytes = try readFileAll(gpa, io, ref_dir ++ "/w_q.i8");
        defer gpa.free(wq_bytes);
        const ws_bytes = try readFileAll(gpa, io, ref_dir ++ "/w_s.f32");
        defer gpa.free(ws_bytes);
        const y_ref_bytes = try readFileAll(gpa, io, ref_dir ++ "/y_ref.f32");
        defer gpa.free(y_ref_bytes);
        const xs_ck_bytes = try readFileAll(gpa, io, ref_dir ++ "/x_s_ck.f32");
        defer gpa.free(xs_ck_bytes);

        // First verify CPU convrot256 matches PyTorch kron(H16, H16)/16 exactly!
        const x_f32: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(x_bytes)));
        const x_rot_ref: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(x_rot_ref_bytes)));
        var blk: [256]f32 = x_f32[0..256].*;
        image_gen.convrot256Cpu(&blk);
        const cpu_m = cosine(&blk, x_rot_ref[0..256]);
        std.debug.print("\n[image_gen] convrot256 CPU vs PyTorch H256: cos={d:.7} max_err={e:.2}\n", .{ cpu_m.cos, cpu_m.max_err });
        try testing.expect(cpu_m.cos > 0.999999 and cpu_m.max_err < 1e-4);

        const d_x = try cuda.memory.alloc(x_bytes.len);
        defer cuda.memory.free(d_x) catch {};
        const d_xq = try cuda.memory.alloc(@as(u64, n_rows) * k_dim);
        defer cuda.memory.free(d_xq) catch {};
        const d_xs = try cuda.memory.alloc(@as(u64, n_rows) * @sizeOf(f32));
        defer cuda.memory.free(d_xs) catch {};
        const d_wq = try cuda.memory.alloc(wq_bytes.len);
        defer cuda.memory.free(d_wq) catch {};
        const d_ws = try cuda.memory.alloc(ws_bytes.len);
        defer cuda.memory.free(d_ws) catch {};
        const d_y = try cuda.memory.alloc(y_ref_bytes.len);
        defer cuda.memory.free(d_y) catch {};

        try cuda.memory.copyHtoD(d_x, x_bytes);
        try cuda.memory.copyHtoD(d_wq, wq_bytes);
        try cuda.memory.copyHtoD(d_ws, ws_bytes);

        try fns.launchConvrotLinear(d_x, d_xq, d_xs, d_wq, d_ws, 0, 0, 0, d_y, n_rows, m_cols, k_dim, 0, 0, null);
        try cuda.Context.synchronize();

        const got_xs = try gpa.alloc(f32, n_rows);
        defer gpa.free(got_xs);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got_xs), d_xs);
        const xs_ck: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(xs_ck_bytes)));
        const xs_m = cosine(got_xs, xs_ck);

        const got_y = try gpa.alloc(f32, @as(usize, n_rows) * m_cols);
        defer gpa.free(got_y);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got_y), d_y);
        const y_ref: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(y_ref_bytes)));
        const y_m = cosine(got_y, y_ref);
        std.debug.print("[image_gen] GPU convrot256+IMMA.16832 vs comfy_kitchen: x_scale cos={d:.6}, Y cos={d:.6} mae={d:.5} max={d:.4}\n", .{
            xs_m.cos, y_m.cos, y_m.mae, y_m.max_err,
        });
        try testing.expect(xs_m.cos > 0.9999);
        try testing.expect(y_m.cos > 0.9995);
    }

    // -------------------------------------------------------------------------
    // 2. Pure INT8 FlashAttention (Q@K^T & P@V on IMMA.16832) vs FP32 & comfy_kitchen
    // -------------------------------------------------------------------------
    {
        const s_q: u32 = 256;
        const s_kv: u32 = 256;
        const n_head: u32 = 4;
        const attn_scale: f32 = 1.0 / @sqrt(128.0);

        const q_bytes = try readFileAll(gpa, io, ref_dir ++ "/attn_q.f32");
        defer gpa.free(q_bytes);
        const k_bytes = try readFileAll(gpa, io, ref_dir ++ "/attn_k.f32");
        defer gpa.free(k_bytes);
        const v_bytes = try readFileAll(gpa, io, ref_dir ++ "/attn_v.f32");
        defer gpa.free(v_bytes);
        const out_fp32_bytes = try readFileAll(gpa, io, ref_dir ++ "/attn_out_fp32.f32");
        defer gpa.free(out_fp32_bytes);
        const out_ck_bytes = try readFileAll(gpa, io, ref_dir ++ "/attn_out_ck_i8.f32");
        defer gpa.free(out_ck_bytes);

        const d_q = try cuda.memory.alloc(q_bytes.len);
        defer cuda.memory.free(d_q) catch {};
        const d_k = try cuda.memory.alloc(k_bytes.len);
        defer cuda.memory.free(d_k) catch {};
        const d_v = try cuda.memory.alloc(v_bytes.len);
        defer cuda.memory.free(d_v) catch {};
        const d_out = try cuda.memory.alloc(out_fp32_bytes.len);
        defer cuda.memory.free(d_out) catch {};
        const scratch = image_gen.KernelFns.AttnScratch.init(s_q, s_kv, n_head);
        const d_scratch = try cuda.memory.alloc(scratch.total_bytes);
        defer cuda.memory.free(d_scratch) catch {};

        try cuda.memory.copyHtoD(d_q, q_bytes);
        try cuda.memory.copyHtoD(d_k, k_bytes);
        try cuda.memory.copyHtoD(d_v, v_bytes);

        try fns.launchFlashAttnInt8(d_q, d_k, d_v, d_scratch, scratch, d_out, s_q, s_kv, n_head, attn_scale, false, 0, null);
        try cuda.Context.synchronize();

        const got_out = try gpa.alloc(f32, @as(usize, s_q) * n_head * 128);
        defer gpa.free(got_out);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(got_out), d_out);

        const ref_fp32: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(out_fp32_bytes)));
        const ref_ck: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(out_ck_bytes)));
        const m_fp32 = cosine(got_out, ref_fp32);
        const m_ck = cosine(got_out, ref_ck);
        std.debug.print("[image_gen] GPU flashAttnInt8Imma128 vs FP32 SDPA: cos={d:.6} mae={d:.5} | vs comfy_kitchen: cos={d:.6}\n", .{
            m_fp32.cos, m_fp32.mae, m_ck.cos,
        });
        try testing.expect(m_fp32.cos > 0.999);
        try testing.expect(m_ck.cos > 0.999);

        // Quick 1024x1024 DiT scale benchmark: 4096 tokens, 32 heads, d_head=128!
        const bench_s: u32 = 4096;
        const bench_h: u32 = 32;
        const bench_bytes: u64 = @as(u64, bench_s) * bench_h * 128 * @sizeOf(f32);
        const b_q = try cuda.memory.alloc(bench_bytes);
        defer cuda.memory.free(b_q) catch {};
        const b_k = try cuda.memory.alloc(bench_bytes);
        defer cuda.memory.free(b_k) catch {};
        const b_v = try cuda.memory.alloc(bench_bytes);
        defer cuda.memory.free(b_v) catch {};
        const b_o = try cuda.memory.alloc(bench_bytes);
        defer cuda.memory.free(b_o) catch {};
        const b_sc = image_gen.KernelFns.AttnScratch.init(bench_s, bench_s, bench_h);
        const b_sc_dev = try cuda.memory.alloc(b_sc.total_bytes);
        defer cuda.memory.free(b_sc_dev) catch {};

        // Warmup + timed 5 iterations
        try fns.launchFlashAttnInt8(b_q, b_k, b_v, b_sc_dev, b_sc, b_o, bench_s, bench_s, bench_h, attn_scale, false, 0, null);
        try cuda.Context.synchronize();
        const t0 = std.Io.Clock.awake.now(io);
        for (0..5) |_| {
            try fns.launchFlashAttnInt8(b_q, b_k, b_v, b_sc_dev, b_sc, b_o, bench_s, bench_s, bench_h, attn_scale, false, 0, null);
        }
        try cuda.Context.synchronize();
        const attn_ms = (@as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6) / 5.0;
        const attn_flops: f64 = 4.0 * @as(f64, bench_s) * @as(f64, bench_s) * 128.0 * @as(f64, bench_h);
        const attn_tops: f64 = attn_flops / (attn_ms * 1e9);
        std.debug.print("[image_gen] 1024x1024 DiT Attention (4096 tok, 32H x 128): {d:.2} ms/layer ({d:.1} TOPS effective)\n", .{ attn_ms, attn_tops });

        // Quick 1024x1024 DiT GEMM roofline benchmark: N=4096, M=12288, K=4096 (412.32 G-ops).
        const gm_n: u32 = 4096;
        const gm_m: u32 = 12288;
        const gm_k: u32 = 4096;
        const g_xq = try cuda.memory.alloc(@as(u64, gm_n) * gm_k);
        defer cuda.memory.free(g_xq) catch {};
        const g_xs = try cuda.memory.alloc(@as(u64, gm_n) * @sizeOf(f32));
        defer cuda.memory.free(g_xs) catch {};
        const g_wq = try cuda.memory.alloc(@as(u64, gm_m) * gm_k);
        defer cuda.memory.free(g_wq) catch {};
        const g_ws = try cuda.memory.alloc(@as(u64, gm_m) * @sizeOf(f32));
        defer cuda.memory.free(g_ws) catch {};
        const g_out = try cuda.memory.alloc(@as(u64, gm_n) * gm_m * @sizeOf(f32));
        defer cuda.memory.free(g_out) catch {};

        try fns.launchConvrotGemmInt8(g_xq, g_xs, g_wq, g_ws, 0, 0, 0, g_out, gm_n, gm_m, gm_k, 0, 0, null);
        try cuda.Context.synchronize();
        const tg0 = std.Io.Clock.awake.now(io);
        const gm_iters: usize = 10;
        for (0..gm_iters) |_| {
            try fns.launchConvrotGemmInt8(g_xq, g_xs, g_wq, g_ws, 0, 0, 0, g_out, gm_n, gm_m, gm_k, 0, 0, null);
        }
        try cuda.Context.synchronize();
        const gm_ms = (@as(f64, @floatFromInt(tg0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6) / @as(f64, @floatFromInt(gm_iters));
        const gm_ops: f64 = 2.0 * @as(f64, gm_n) * @as(f64, gm_m) * @as(f64, gm_k);
        const gm_tops: f64 = gm_ops / (gm_ms * 1e9);
        std.debug.print("[image_gen] 1024x1024 DiT GEMM (4096x12288x4096 IMMA): {d:.2} ms ({d:.1} TOPS effective)\n", .{ gm_ms, gm_tops });
    }
}
