//! Research measurement harness for ticket `#12`:
//! Mid-context history edit repair on Hybrid Gated DeltaNet + QSA (`Qwen4-35B-A3B`).
//!
//! Measures:
//! - **Experiment A (`Delta = 0`, EditLocal `W in {0, 32, 64, 128, 256, 512}`)**:
//!   1. Per-layer Gated DeltaNet `ssm_state` Frobenius drift decay vs distance `W`
//!      across all 30 DeltaNet layers.
//!   2. Output KL divergence `KL(P_exact || P_approx)`, top-1 agreement, and 8-token
//!      greedy match across 3 edit types (`direct`, `2-hop`, `irrelevant`) on a
//!      `~2300`-token prompt (exercising sparse top-512 QSA `pos >= 2048`).
//! - **Experiment B (`Delta = +16` insertion + In-Place RoPE KV/idx_k Re-Rotation `R(+16)`)**:
//!   Compares naive KV shift (no RoPE re-rotation) vs exact relative RoPE rotation
//!   `K_new = R(+16) K_old` on both `kv` (F16) and `idx_k` (F32) + `EditLocal W`.

const std = @import("std");
const cuda = @import("cuda");
const models = @import("models");
const serve = @import("serve");
const options = @import("serve_options");
const main_images = @import("main_images");
const mtp_images = @import("mtp_images");
const prefill_images = @import("prefill_images");

const testing = std.testing;
const io = testing.io;
const main_model = models.qwen4_35b_a3b;
const main_layout = main_model.layout;
const dims = main_model.dims;

const rope_dims: u32 = dims.rope_dims; // 64
const rope_half: u32 = rope_dims / 2; // 32
const head_dim: u32 = dims.head_dim; // 256
const n_kv: u32 = dims.n_kv_head; // 2
const kv_width: usize = @as(usize, n_kv) * head_dim; // 512
const kpool: u32 = dims.compress_ratio; // 8
const idx_dim: u32 = dims.indexer_dim; // 128
const max_rows: u32 = main_model.limits.max_rows;

const inv_freqs: [rope_half]f32 = blk: {
    @setEvalBranchQuota(100_000);
    var table: [rope_half]f32 = undefined;
    for (0..rope_half) |i| {
        const exp_val = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rope_dims));
        table[i] = @floatCast(std.math.pow(f64, @as(f64, dims.rope_freq_base), exp_val));
    }
    break :blk table;
};

fn computeKlAndTop1(p_logits: []const f32, q_logits: []const f32) struct { kl: f64, p_top1: u32, q_top1: u32 } {
    var p_max: f32 = -std.math.inf(f32);
    var q_max: f32 = -std.math.inf(f32);
    var p_top1: u32 = 0;
    var q_top1: u32 = 0;
    for (p_logits, q_logits, 0..) |pv, qv, i| {
        if (pv > p_max) {
            p_max = pv;
            p_top1 = @intCast(i);
        }
        if (qv > q_max) {
            q_max = qv;
            q_top1 = @intCast(i);
        }
    }
    var p_sum: f64 = 0;
    var q_sum: f64 = 0;
    for (p_logits, q_logits) |pv, qv| {
        p_sum += @exp(@as(f64, pv - p_max));
        q_sum += @exp(@as(f64, qv - q_max));
    }
    const log_p_z = @log(p_sum);
    const log_q_z = @log(q_sum);
    var kl: f64 = 0;
    for (p_logits, q_logits) |pv, qv| {
        const lp = @as(f64, pv - p_max) - log_p_z;
        const lq = @as(f64, qv - q_max) - log_q_z;
        const p = @exp(lp);
        if (p > 1e-12) kl += p * (lp - lq);
    }
    return .{ .kl = @max(0.0, kl), .p_top1 = p_top1, .q_top1 = q_top1 };
}

/// Computes mean and max relative Frobenius drift across all 30 DeltaNet `ssm_state` layers.
fn gdnFrobeniusDrift(state_a: []const u8, state_b: []const u8, pos: usize) struct { mean: f64, max: f64, min: f64 } {
    const ssm_slots: u32 = @max(max_rows, main_model.limits.max_slots);
    const ring_slot: usize = (pos + ssm_slots - 1) % ssm_slots;
    var sum_rel: f64 = 0;
    var max_rel: f64 = 0;
    var min_rel: f64 = 1e9;
    var count: usize = 0;

    inline for (main_layout.per_slot_states) |s| {
        if (comptime s.uses_solo_ring) {
            const off = @as(usize, @intCast(s.offset)) + ring_slot * s.slot_bytes;
            const fa: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, state_a[off..][0..s.slot_bytes]));
            const fb: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, state_b[off..][0..s.slot_bytes]));
            var diff_sq: f64 = 0;
            var ref_sq: f64 = 0;
            for (fa, fb) |a, b| {
                const d = @as(f64, a) - @as(f64, b);
                diff_sq += d * d;
                ref_sq += @as(f64, a) * @as(f64, a);
            }
            const rel = if (ref_sq > 0) @sqrt(diff_sq / ref_sq) else 0.0;
            sum_rel += rel;
            max_rel = @max(max_rel, rel);
            min_rel = @min(min_rel, rel);
            count += 1;
        }
    }
    return .{ .mean = sum_rel / @as(f64, @floatFromInt(count)), .max = max_rel, .min = min_rel };
}

/// Copies only per-slot recurrent states (`ssm_state`, `ssm_conv`, `ple_conv`, `idx_k` raw ring)
/// from `src_state` into `dst_state`.
fn copyRecurrentFrom(dst_state: []u8, src_state: []const u8) void {
    const ssm_slots: u32 = @max(max_rows, main_model.limits.max_slots);
    inline for (main_layout.per_slot_states) |s| {
        if (comptime !s.is_host) {
            const mult: usize = if (comptime s.uses_solo_ring) ssm_slots else 1;
            const bytes = s.slot_bytes * mult;
            const off: usize = @intCast(s.offset);
            @memcpy(dst_state[off..][0..bytes], src_state[off..][0..bytes]);
        }
    }
}

/// Shifts F16 `kv` entries `[from_pos .. old_len)` to `[from_pos + delta .. old_len + delta)`
/// and F32 `idx_k` pools `[from_pos/8 .. old_len/8)` by `+delta/8`, optionally applying
/// exact relative RoPE rotation `R(+delta)` in-place to the 64 rotary dims of K and `idx_k`.
fn shiftAndRotateKv(state: []u8, from_pos: usize, old_len: usize, delta: usize, apply_rope: bool) void {
    std.debug.assert((delta % kpool) == 0);
    std.debug.assert((from_pos % kpool) == 0);

    var cos_d: [rope_half]f32 = undefined;
    var sin_d: [rope_half]f32 = undefined;
    for (0..rope_half) |i| {
        const angle = @as(f32, @floatFromInt(delta)) * inv_freqs[i];
        cos_d[i] = @cos(angle);
        sin_d[i] = @sin(angle);
    }

    // 1. Shift (+ optionally rotate K) in all 10 QSA `kv` F16 buffers.
    inline for (main_layout.kv_full_buffers) |kv| {
        if (comptime !kv.is_host) {
            const base_off: usize = @intCast(kv.offset);
            const pos_bytes: usize = @intCast(kv.pos_bytes);
            // Copy backwards to handle overlapping `[from_pos .. old_len)` -> `[from_pos + delta ..)`.
            var p: usize = old_len;
            while (p > from_pos) {
                p -= 1;
                const src_off = base_off + p * pos_bytes;
                const dst_off = base_off + (p + delta) * pos_bytes;
                @memcpy(state[dst_off..][0..pos_bytes], state[src_off..][0..pos_bytes]);
                if (apply_rope) {
                    const k_f16: []f16 = @alignCast(std.mem.bytesAsSlice(f16, state[dst_off..][0 .. kv_width * @sizeOf(f16)]));
                    for (0..n_kv) |h| {
                        const kh = k_f16[h * head_dim ..][0..head_dim];
                        for (0..rope_half) |m| {
                            const x0: f32 = kh[m];
                            const x1: f32 = kh[m + rope_half];
                            kh[m] = @floatCast(x0 * cos_d[m] - x1 * sin_d[m]);
                            kh[m + rope_half] = @floatCast(x0 * sin_d[m] + x1 * cos_d[m]);
                        }
                    }
                }
            }
        }
    }

    // 2. Shift (+ optionally rotate) pooled `idx_k` F32 entries (linear in pool mean!).
    const idx_raw_ring: u32 = blk: {
        const need = kpool + max_rows;
        var cap: u32 = 128;
        while (cap < need) cap *= 2;
        break :blk cap;
    };
    const pool_base_f32: usize = @as(usize, main_model.limits.max_slots) * idx_raw_ring * idx_dim;
    const pool_from = from_pos / kpool;
    const pool_old = old_len / kpool;
    const pool_delta = delta / kpool;

    inline for (main_layout.model_bound.visits) |entry| {
        if (entry.visit.layer) |l| {
            inline for (entry.visit.block.state) |slot| {
                if (comptime std.mem.eql(u8, slot.field, "idx_k")) {
                    const loc = comptime main_layout.findStateLoc(l, "idx_k");
                    const off: usize = @intCast(loc.offset);
                    const total_f32 = pool_base_f32 + (pool_old + pool_delta + 1) * idx_dim;
                    const arr: []f32 = @alignCast(std.mem.bytesAsSlice(f32, state[off..][0 .. total_f32 * @sizeOf(f32)]));
                    var pi: usize = pool_old;
                    while (pi > pool_from) {
                        pi -= 1;
                        const src = arr[pool_base_f32 + pi * idx_dim ..][0..idx_dim];
                        const dst = arr[pool_base_f32 + (pi + pool_delta) * idx_dim ..][0..idx_dim];
                        @memcpy(dst, src);
                        if (apply_rope) {
                            for (0..rope_half) |m| {
                                const x0 = dst[m];
                                const x1 = dst[m + rope_half];
                                dst[m] = x0 * cos_d[m] - x1 * sin_d[m];
                                dst[m + rope_half] = x0 * sin_d[m] + x1 * cos_d[m];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Runs `tokens[start .. end)` through `sess` using `prefill_gpu` (batched) or `main_gpu` (1-tok),
/// leaving `main_gpu` logits populated for the last processed token (`end - 1`).
fn runRange(
    sess: *serve.session.Qwen4Session,
    tokens: []const u32,
    start: usize,
    end: usize,
    ple_batch: []f32,
    tok_batch: []u32,
) !void {
    const ple_dim = dims.ple_dim;
    const prefill_rows = models.qwen4_prefill.limits.max_rows;
    var pos = start;
    // Use prefill_gpu for bulk tokens up to `end - 1`, then run final token on `main_gpu` so logits are ready.
    const bulk_end = if (end > start) end - 1 else start;
    if (sess.prefill_gpu) |*p| {
        while (pos < bulk_end) {
            const rem = bulk_end - pos;
            const chunk = @min(rem, prefill_rows);
            for (0..chunk) |i| {
                tok_batch[i] = tokens[pos + i];
                const pv = try sess.ple.gather(io, tokens, pos + i);
                @memcpy(ple_batch[i * ple_dim ..][0..ple_dim], pv);
            }
            try p.setPositionAsync(@intCast(pos));
            try p.setRowsAsync(@intCast(chunk));
            try p.writeRowsAsync("tokens", std.mem.sliceAsBytes(tok_batch[0..chunk]));
            try p.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(ple_batch[0 .. chunk * ple_dim]));
            try p.enqueue(if (chunk == prefill_rows) .ops_graph else .ops);
            try p.wait();
            pos += chunk;
        }
    }
    while (pos < end) : (pos += 1) {
        const pv = try sess.ple.gather(io, tokens, pos);
        const t = [_]u32{tokens[pos]};
        try sess.main_gpu.setStepAsync(@intCast(pos), 1);
        try sess.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(&t));
        try sess.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(pv));
        try sess.main_gpu.run(.phases_graph);
    }
}

/// Generates `n_gen` greedy tokens starting from `first_tok` at position `start_pos`.
fn decodeGreedy(
    sess: *serve.session.Qwen4Session,
    gpa: std.mem.Allocator,
    prefix: []const u32,
    first_tok: u32,
    n_gen: usize,
) ![]u32 {
    var seq: std.ArrayListUnmanaged(u32) = .empty;
    defer seq.deinit(gpa);
    try seq.appendSlice(gpa, prefix);
    try seq.append(gpa, first_tok);

    const out = try gpa.alloc(u32, n_gen);
    out[0] = first_tok;
    var cur = first_tok;
    for (1..n_gen) |step| {
        const pos = seq.items.len - 1;
        const pv = try sess.ple.gather(io, seq.items, pos);
        const t = [_]u32{cur};
        try sess.main_gpu.setStepAsync(@intCast(pos), 1);
        try sess.main_gpu.writeRowsAsync("tokens", std.mem.sliceAsBytes(&t));
        try sess.main_gpu.writeRowsAsync("ple_embd", std.mem.sliceAsBytes(pv));
        try sess.main_gpu.enqueue(.phases_graph);
        var top1: [2]u32 = undefined;
        try sess.main_gpu.readInts("top1", &top1);
        cur = top1[0];
        out[step] = cur;
        try seq.append(gpa, cur);
    }
    return out;
}

test "ticket #12: mid-context edit repair (EditLocal + GDN Frobenius drift + RoPE KV shift)" {
    if (comptime main_model.limits.kv_format != .f16 or main_model.limits.max_slots != 1) {
        std.debug.print("skipped: run with -Dmax-ctx=4096 -Dmax-rows=1 -Dmax-slots=1 -Dprefill-rows=32 -Dact-bits=8\n", .{});
        return error.SkipZigTest;
    }

    const gpa = std.heap.page_allocator;
    var sess = serve.session.Qwen4Session.init(gpa, io, .{
        .model_path = options.default_model_path,
        .enable_mtp = false,
        .prefix_cache_bytes = 0,
    }, main_images.images, mtp_images.images, prefill_images.images) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("skipped: no weights file at {s}\n", .{options.default_model_path});
            return error.SkipZigTest;
        },
        else => |other| return other,
    };
    defer sess.deinit();

    const state_bytes: usize = @intCast(main_layout.state_bytes);
    const vocab = dims.vocab;
    std.debug.print("\n[#12] Loaded Qwen4 F16 max_ctx={d}, state_bytes={d} MiB, vram={d}/{d} MiB\n", .{
        main_model.limits.max_ctx, state_bytes >> 20, sess.vram_used_mib, sess.vram_total_mib,
    });

    // Build a structured ~2300-token document (activates sparse QSA at pos >= 2048).
    var doc_prefix: std.ArrayListUnmanaged(u8) = .empty;
    defer doc_prefix.deinit(gpa);
    try doc_prefix.appendSlice(gpa, "Technical Specification Archive.\n");
    for (0..38) |i| {
        var line: [160]u8 = undefined;
        const s = std.fmt.bufPrint(&line, "Section {d:0>2}: Subsystem module M{d:0>2} operates at nominal voltage 12.4V with thermal limit 75C and checksum 0xA{d:0>3}.\n", .{ i, i, i * 17 }) catch unreachable;
        try doc_prefix.appendSlice(gpa, s);
    }
    const prefix_toks = try sess.tok.encode(gpa, doc_prefix.items, false);
    defer gpa.free(prefix_toks);

    // Align `edit_pos` to a multiple of 8 (`kpool`) near ~1024.
    const edit_pos: usize = (prefix_toks.len / kpool) * kpool;

    // Build the 32-token editable span (exact same length for Experiment A).
    const span_orig_txt = "CRITICAL RECORD: The primary vault authorization code is ALPHA-7391 and the backup multiplier factor is 3.\n";
    const span_direct_txt = "CRITICAL RECORD: The primary vault authorization code is OMEGA-4820 and the backup multiplier factor is 3.\n";
    const span_2hop_txt = "CRITICAL RECORD: The primary vault authorization code is ALPHA-7391 and the backup multiplier factor is 7.\n";
    const span_irrel_txt = "ARCHIVAL NOTICE: The hallway lighting schedule is set to WARM-3200K and the lobby thermostat setting is 3.\n";

    // Build ~1250 tokens of downstream context + final question.
    var doc_suffix: std.ArrayListUnmanaged(u8) = .empty;
    defer doc_suffix.deinit(gpa);
    for (40..84) |i| {
        var line: [160]u8 = undefined;
        const s = std.fmt.bufPrint(&line, "Appendix {d:0>2}: Telemetry sensor S{d:0>2} reported 99.8 percent uptime over 14 days with latency 4.2ms and buffer 64KB.\n", .{ i, i }) catch unreachable;
        try doc_suffix.appendSlice(gpa, s);
    }
    try doc_suffix.appendSlice(gpa, "Rule: To compute the derived key, multiply the backup multiplier factor from the CRITICAL RECORD by 10.\n");

    const q_direct = "Question: What is the exact primary vault authorization code from the CRITICAL RECORD? Answer concisely: ";
    const q_2hop = "Question: Using the Rule, what is the derived key (backup multiplier factor times 10)? Answer with the number: ";

    const ple_batch = try gpa.alloc(f32, models.qwen4_prefill.limits.max_rows * dims.ple_dim);
    defer gpa.free(ple_batch);
    const tok_batch = try gpa.alloc(u32, models.qwen4_prefill.limits.max_rows);
    defer gpa.free(tok_batch);

    const ckpt_state = try gpa.alloc(u8, state_bytes);
    defer gpa.free(ckpt_state);
    const base_state = try gpa.alloc(u8, state_bytes);
    defer gpa.free(base_state);
    const exact_state = try gpa.alloc(u8, state_bytes);
    defer gpa.free(exact_state);
    const work_state = try gpa.alloc(u8, state_bytes);
    defer gpa.free(work_state);

    const exact_logits = try gpa.alloc(f32, vocab);
    defer gpa.free(exact_logits);
    const approx_logits = try gpa.alloc(f32, vocab);
    defer gpa.free(approx_logits);

    // Helper to build full prompt tokens with exact `span_len` padding if needed.
    const orig_span_toks = try sess.tok.encode(gpa, span_orig_txt, false);
    defer gpa.free(orig_span_toks);
    const suf_direct_toks = blk: {
        const s = try std.mem.concat(gpa, u8, &.{ doc_suffix.items, q_direct });
        defer gpa.free(s);
        break :blk try sess.tok.encode(gpa, s, false);
    };
    defer gpa.free(suf_direct_toks);
    const suf_2hop_toks = blk: {
        const s = try std.mem.concat(gpa, u8, &.{ doc_suffix.items, q_2hop });
        defer gpa.free(s);
        break :blk try sess.tok.encode(gpa, s, false);
    };
    defer gpa.free(suf_2hop_toks);

    const Cases = struct {
        name: []const u8,
        span_txt: []const u8,
        suffix: []const u32,
    };
    const cases = [_]Cases{
        .{ .name = "direct", .span_txt = span_direct_txt, .suffix = suf_direct_toks },
        .{ .name = "2-hop", .span_txt = span_2hop_txt, .suffix = suf_2hop_toks },
        .{ .name = "irrelevant", .span_txt = span_irrel_txt, .suffix = suf_direct_toks },
    };

    // Capture shared checkpoint at `edit_pos` once.
    try sess.main_gpu.reset();
    try runRange(&sess, prefix_toks[0..edit_pos], 0, edit_pos, ple_batch, tok_batch);
    try cuda.memory.copyDtoH(ckpt_state, sess.main_gpu.state);
    std.debug.print("[#12] Checkpoint captured at edit_pos={d}, orig_span_len={d}\n", .{ edit_pos, orig_span_toks.len });

    // ---- EXPERIMENT A: Delta = 0, EditLocal W in {0, 32, 64, 128, 256, 512} ----
    std.debug.print("\n=== EXPERIMENT A: Mid-Context Edit (Delta=0) — GDN Drift & KL vs EditLocal W ===\n", .{});
    const windows = [_]usize{ 0, 32, 64, 128, 256, 512 };
    const tail_refresh: usize = 32; // Re-run final question tokens so GDN/attention reads updated KV.

    for (cases) |c| {
        // Build original prompt (aligned to same span length as edited prompt).
        const raw_edit_span = try sess.tok.encode(gpa, c.span_txt, false);
        defer gpa.free(raw_edit_span);
        const span_len = @min(orig_span_toks.len, raw_edit_span.len);

        const orig_prompt = try std.mem.concat(gpa, u32, &.{ prefix_toks[0..edit_pos], orig_span_toks[0..span_len], c.suffix });
        defer gpa.free(orig_prompt);
        const edit_prompt = try std.mem.concat(gpa, u32, &.{ prefix_toks[0..edit_pos], raw_edit_span[0..span_len], c.suffix });
        defer gpa.free(edit_prompt);
        const total_len = edit_prompt.len;

        // 1. Run original prompt from checkpoint -> `base_state`.
        try cuda.memory.copyHtoD(sess.main_gpu.state, ckpt_state);
        try runRange(&sess, orig_prompt, edit_pos, total_len, ple_batch, tok_batch);
        try cuda.memory.copyDtoH(base_state, sess.main_gpu.state);

        // 2. Run exact full re-prefill of edited prompt from checkpoint -> `exact_logits` + timing.
        try cuda.memory.copyHtoD(sess.main_gpu.state, ckpt_state);
        const t0 = std.Io.Timestamp.now(io, .awake);
        try runRange(&sess, edit_prompt, edit_pos, total_len, ple_batch, tok_batch);
        const exact_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
        try sess.main_gpu.readRows("logits", exact_logits);
        try cuda.memory.copyDtoH(exact_state, sess.main_gpu.state);

        const exact_metrics = computeKlAndTop1(exact_logits, exact_logits);
        const exact_gen = try decodeGreedy(&sess, gpa, edit_prompt, exact_metrics.p_top1, 8);
        defer gpa.free(exact_gen);
        const exact_str = try sess.tok.decode(gpa, exact_gen);
        defer gpa.free(exact_str);

        std.debug.print("\n--- Case [{s}] (len={d}, edit_pos={d}, span={d}, exact_reprefill={d:.1} ms, exact_gen=\"{s}\") ---\n", .{
            c.name, total_len, edit_pos, span_len, exact_ms, exact_str,
        });
        std.debug.print("  W     | GDN drift (mean/max) | KL(P||Q)    | top1 | gen8/8 | repair_ms | speedup\n", .{});

        for (windows) |w| {
            // Measure GDN Frobenius drift at exact distance `edit_pos + span_len + w` vs original prompt.
            const probe_pos = edit_pos + span_len + w;
            try cuda.memory.copyHtoD(sess.main_gpu.state, ckpt_state);
            try runRange(&sess, orig_prompt, edit_pos, probe_pos, ple_batch, tok_batch);
            try cuda.memory.copyDtoH(work_state, sess.main_gpu.state);
            try cuda.memory.copyHtoD(sess.main_gpu.state, ckpt_state);
            try runRange(&sess, edit_prompt, edit_pos, probe_pos, ple_batch, tok_batch);
            try cuda.memory.copyDtoH(exact_state, sess.main_gpu.state);
            const drift = gdnFrobeniusDrift(exact_state, work_state, probe_pos);

            // Now run EditLocal repair: start from `base_state` (downstream KV intact),
            // restore recurrent state at `edit_pos`, recompute `[edit_pos .. probe_pos)`,
            // then restore downstream recurrent state from `base_state` (at `total_len - tail_refresh`?
            // No: keep `base_state`'s KV and re-run only the final `tail_refresh` question tokens!).
            @memcpy(work_state, base_state);
            copyRecurrentFrom(work_state, ckpt_state);
            try cuda.memory.copyHtoD(sess.main_gpu.state, work_state);

            const tr0 = std.Io.Timestamp.now(io, .awake);
            try runRange(&sess, edit_prompt, edit_pos, probe_pos, ple_batch, tok_batch);
            // Jump directly to final `tail_refresh` question tokens (reusing untouched downstream KV & idx_k!).
            try runRange(&sess, edit_prompt, total_len - tail_refresh, total_len, ple_batch, tok_batch);
            const repair_ms = @as(f64, @floatFromInt(tr0.untilNow(io, .awake).toNanoseconds())) / 1e6;

            try sess.main_gpu.readRows("logits", approx_logits);
            const m = computeKlAndTop1(exact_logits, approx_logits);
            const approx_gen = try decodeGreedy(&sess, gpa, edit_prompt, m.q_top1, 8);
            defer gpa.free(approx_gen);
            var gen_match: usize = 0;
            for (exact_gen, approx_gen) |a, b| {
                if (a == b) gen_match += 1;
            }
            std.debug.print("  W={d:<3} | {d:.4} / {d:.4}      | {e:<11.3} | {s:<4} | {d}/8    | {d:>7.1}ms | {d:>5.2}x\n", .{
                w, drift.mean, drift.max, m.kl, if (m.p_top1 == m.q_top1) "OK" else "MISS", gen_match, repair_ms, exact_ms / repair_ms,
            });
        }
    }

    // ---- EXPERIMENT B: Delta = +16 insertion + In-Place RoPE KV Re-Rotation R(+16) ----
    std.debug.print("\n=== EXPERIMENT B: Length-Changing Edit (Delta=+16) — Naive Shift vs RoPE R(+16) Re-Rotation ===\n", .{});
    const delta: usize = 16;
    const extra_ins_txt = " [URGENT OVERRIDE APPROVED BY SECURITY DIRECTOR ON DUTY] ";
    const extra_raw = try sess.tok.encode(gpa, extra_ins_txt, false);
    defer gpa.free(extra_raw);
    var ins_16: [delta]u32 = undefined;
    for (0..delta) |i| ins_16[i] = extra_raw[i % extra_raw.len];

    const orig_b = try std.mem.concat(gpa, u32, &.{ prefix_toks[0..edit_pos], orig_span_toks, suf_direct_toks });
    defer gpa.free(orig_b);
    const edited_b = try std.mem.concat(gpa, u32, &.{ prefix_toks[0..edit_pos], &ins_16, orig_span_toks, suf_direct_toks });
    defer gpa.free(edited_b);

    // Build `base_state` for `orig_b`.
    try cuda.memory.copyHtoD(sess.main_gpu.state, ckpt_state);
    try runRange(&sess, orig_b, edit_pos, orig_b.len, ple_batch, tok_batch);
    try cuda.memory.copyDtoH(base_state, sess.main_gpu.state);

    // Exact full re-prefill of `edited_b` (length = orig_b.len + 16).
    try cuda.memory.copyHtoD(sess.main_gpu.state, ckpt_state);
    const tb0 = std.Io.Timestamp.now(io, .awake);
    try runRange(&sess, edited_b, edit_pos, edited_b.len, ple_batch, tok_batch);
    const exact_b_ms = @as(f64, @floatFromInt(tb0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    try sess.main_gpu.readRows("logits", exact_logits);
    const exact_b_m = computeKlAndTop1(exact_logits, exact_logits);
    const exact_b_gen = try decodeGreedy(&sess, gpa, edited_b, exact_b_m.p_top1, 8);
    defer gpa.free(exact_b_gen);
    const exact_b_str = try sess.tok.decode(gpa, exact_b_gen);
    defer gpa.free(exact_b_str);
    std.debug.print("  Exact re-prefill (len={d}, Delta=+{d}): {d:.1} ms, gen=\"{s}\"\n", .{ edited_b.len, delta, exact_b_ms, exact_b_str });
    std.debug.print("  Mode               | KL(P||Q)    | top1 | gen8/8 | repair_ms | speedup\n", .{});

    const BMode = struct { name: []const u8, rope: bool, w: usize };
    const b_modes = [_]BMode{
        .{ .name = "shift_no_rope W=0 ", .rope = false, .w = 0 },
        .{ .name = "shift_no_rope W=64", .rope = false, .w = 64 },
        .{ .name = "shift+RoPE    W=0 ", .rope = true, .w = 0 },
        .{ .name = "shift+RoPE    W=64", .rope = true, .w = 64 },
        .{ .name = "shift+RoPE   W=256", .rope = true, .w = 256 },
    };

    for (b_modes) |bm| {
        @memcpy(work_state, base_state);
        const tr0 = std.Io.Timestamp.now(io, .awake);
        shiftAndRotateKv(work_state, edit_pos, orig_b.len, delta, bm.rope);
        copyRecurrentFrom(work_state, ckpt_state);
        try cuda.memory.copyHtoD(sess.main_gpu.state, work_state);
        try runRange(&sess, edited_b, edit_pos, edit_pos + delta + bm.w, ple_batch, tok_batch);
        try runRange(&sess, edited_b, edited_b.len - tail_refresh, edited_b.len, ple_batch, tok_batch);
        const rep_ms = @as(f64, @floatFromInt(tr0.untilNow(io, .awake).toNanoseconds())) / 1e6;

        try sess.main_gpu.readRows("logits", approx_logits);
        const m = computeKlAndTop1(exact_logits, approx_logits);
        const ag = try decodeGreedy(&sess, gpa, edited_b, m.q_top1, 8);
        defer gpa.free(ag);
        var gm: usize = 0;
        for (exact_b_gen, ag) |a, b| {
            if (a == b) gm += 1;
        }
        std.debug.print("  {s} | {e:<11.3} | {s:<4} | {d}/8    | {d:>7.1}ms | {d:>5.2}x\n", .{
            bm.name, m.kl, if (m.p_top1 == m.q_top1) "OK" else "MISS", gm, rep_ms, exact_b_ms / rep_ms,
        });
    }
}
