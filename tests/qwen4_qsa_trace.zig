//! QSA sparse block access-pattern tracer for Qwen4-35B-A3B (`#6`).
//!
//! Prefills a realistic long prompt (~24k tokens from repo source + design
//! docs) using the shared-state batched prefill engine, then decodes 256 tokens
//! greedily while capturing the top-512 selected 4-token block IDs from all 10
//! backbone QSA layers (`blk.3, 7, ..., 39`) plus `blk.40` MTP (`n_layers=11`).
//!
//! Writes a compact binary trace to `zig-out/bench/qsa_trace_24k.bin` for
//! offline analysis and 2-tier KV cache simulation by `tools/qsa_sim.py`.

const std = @import("std");
const cuda = @import("cuda");
const models = @import("models");
const serve = @import("serve");
const tokenizer = @import("tokenizer");
const serve_options = @import("serve_options");

const main_model = models.qwen4_35b_a3b;
const main_layout = main_model.layout;

const main_images = @import("main_images").images;
const mtp_images = @import("mtp_images").images;
const prefill_images = @import("prefill_images").images;

const n_backbone_qsa: usize = 10;
const n_total_layers: usize = 11; // 10 backbone QSA + 1 MTP blk.40
const top_blocks: usize = main_model.dims.indexer_top_k / main_model.dims.compress_ratio; // 512
const kpool: u32 = main_model.dims.compress_ratio; // 4
const target_prompt_tokens: usize = 24_576;
const decode_steps: usize = 256;
const hc_row_bytes: usize = main_model.dims.hcDim() * @sizeOf(f32);
const ple_dim: usize = main_model.dims.ple_dim;
const trace_magic: u32 = 0x51534154; // "QSAT"

const Error = error{
    OutOfMemory,
    InvalidArguments,
    PromptTooShort,
    WriteFailed,
    ReadFailed,
} || serve.session.Error || cuda.Error;

const qsa_select_indices: [n_backbone_qsa]usize = blk: {
    @setEvalBranchQuota(20_000_000);
    var out: [n_backbone_qsa]usize = undefined;
    var count: usize = 0;
    var launch_idx: usize = 0;
    for (main_layout.model_bound.visits) |entry| {
        for (main_layout.phasesOf(entry.variant, .phases)) |phase| {
            if (std.mem.eql(u8, phase.name, "qsa_idx_select")) {
                out[count] = launch_idx;
                count += 1;
            }
            launch_idx += 1;
        }
    }
    std.debug.assert(count == n_backbone_qsa);
    break :blk out;
};

const total_launches: usize = main_layout.launches(.phases).len;

/// Entry point for `trace-qsa`.
pub fn main(init: std.process.Init) Error!void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_path: []const u8 = serve_options.default_model_path;
    var out_path: []const u8 = "zig-out/bench/qsa_trace_24k.bin";
    var target_len: usize = target_prompt_tokens;
    var n_decode: usize = decode_steps;

    var arg_i: usize = 1;
    while (arg_i < args.len) : (arg_i += 1) {
        if (std.mem.eql(u8, args[arg_i], "--model") and arg_i + 1 < args.len) {
            arg_i += 1;
            model_path = args[arg_i];
        } else if (std.mem.eql(u8, args[arg_i], "--out") and arg_i + 1 < args.len) {
            arg_i += 1;
            out_path = args[arg_i];
        } else if (std.mem.eql(u8, args[arg_i], "--prompt-tokens") and arg_i + 1 < args.len) {
            arg_i += 1;
            target_len = std.fmt.parseInt(usize, args[arg_i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, args[arg_i], "--steps") and arg_i + 1 < args.len) {
            arg_i += 1;
            n_decode = std.fmt.parseInt(usize, args[arg_i], 10) catch return error.InvalidArguments;
        }
    }

    const max_allowed = main_model.limits.max_ctx - n_decode - 64;
    if (target_len > max_allowed) target_len = max_allowed;

    std.debug.print(
        "trace-qsa: loading Qwen4-35B-A3B (target_prompt={d} tok, decode={d} steps, max_ctx={d})...\n",
        .{ target_len, n_decode, main_model.limits.max_ctx },
    );

    var sess = try serve.session.DefaultSession.init(gpa, io, .{
        .model_path = model_path,
        .ple_mode = .mmap,
        .enable_mtp = true,
    }, main_images, mtp_images, prefill_images);
    defer sess.deinit();

    std.debug.print("trace-qsa: loaded (vram={d}/{d} MiB)\n", .{ sess.vram_used_mib, sess.vram_total_mib });

    // Build a realistic long technical prompt from repository documentation and
    // kernel source files, trimmed to `target_len` tokens with a real question.
    const prompt_ids = try buildLongPrompt(gpa, io, &sess.tok, target_len);
    defer gpa.free(prompt_ids);
    std.debug.print("trace-qsa: built prompt of {d} tokens ({d} 4-tok pools)\n", .{
        prompt_ids.len, prompt_ids.len / kpool,
    });

    const t_pf0 = std.Io.Timestamp.now(io, .awake);
    var cur_tok = try sess.prefillGreedy(prompt_ids);
    const t_pf1 = std.Io.Timestamp.now(io, .awake);
    const pf_ms = @as(f64, @floatFromInt(t_pf0.durationTo(t_pf1).toNanoseconds())) / 1e6;
    std.debug.print("trace-qsa: prefill {d} tok in {d:.1} ms ({d:.1} tok/s)\n", .{
        prompt_ids.len, pf_ms, @as(f64, @floatFromInt(prompt_ids.len)) * 1000.0 / @max(1.0, pf_ms),
    });

    // Keep full token history so host PLE gather hashes exact n-grams.
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.ensureTotalCapacity(gpa, prompt_ids.len + n_decode + 2);
    try history.appendSlice(gpa, prompt_ids);

    // Output trace buffer: [step][layer][top_blocks] u32.
    const trace_elems = n_decode * n_total_layers * top_blocks;
    const trace = try gpa.alloc(u32, trace_elems);
    defer gpa.free(trace);
    @memset(trace, 0);

    var sel_cells: [main_model.dims.indexer_top_k]u32 = undefined;
    var gen_tokens = try gpa.alloc(u32, n_decode);
    defer gpa.free(gen_tokens);

    try sess.main_gpu.setRows(1);
    if (sess.mtp_gpu) |*mtp| try mtp.setRows(1);

    const t_dec0 = std.Io.Timestamp.now(io, .awake);
    for (0..n_decode) |step| {
        gen_tokens[step] = cur_tok;
        const pos = history.items.len;
        try history.append(gpa, cur_tok);

        const ple_vals = try sess.gatherPle(history.items, pos);
        try sess.main_gpu.writeRows("tokens", std.mem.asBytes(&cur_tok));
        try sess.main_gpu.writeRows("ple_embd", std.mem.sliceAsBytes(ple_vals[0..ple_dim]));

        // Run backbone in 11 segments, pausing right after each QSA layer's
        // `qsa_idx_select` to read back its top-512 selected block IDs.
        var launch_cursor: usize = 0;
        for (qsa_select_indices, 0..) |sel_idx, qsa_layer| {
            const count = sel_idx + 1 - launch_cursor;
            try sess.main_gpu.enqueuePart(.phases, launch_cursor, count);
            try sess.main_gpu.wait();
            try cuda.memory.copyDtoH(
                std.mem.sliceAsBytes(&sel_cells),
                sess.main_gpu.registerPtr("qsa_sel_cells", 0),
            );
            const dst = trace[(step * n_total_layers + qsa_layer) * top_blocks ..][0..top_blocks];
            for (0..top_blocks) |r| {
                dst[r] = sel_cells[r * kpool] / kpool;
            }
            launch_cursor = sel_idx + 1;
        }
        // Finish remaining launches through Head + advance.
        try sess.main_gpu.enqueuePart(.phases, launch_cursor, total_launches - launch_cursor);
        try sess.main_gpu.wait();
        sess.main_gpu.pos += 1;

        var top1_words: [2]u32 = undefined;
        try cuda.memory.copyDtoH(
            std.mem.sliceAsBytes(&top1_words),
            sess.main_gpu.registerPtr("top1", 0),
        );
        const next_tok = top1_words[0];

        // Run blk.40 MTP draft step on `(cur_tok, prev_h)` -> updates blk.40 KV
        // and produces blk.40's own top-512 QSA block selection.
        if (sess.mtp_gpu) |*mtp| {
            try mtp.writeRows("tokens", std.mem.asBytes(&cur_tok));
            try cuda.memory.copyDtoDAsync(
                mtp.registerPtr("mtp_h", 0),
                sess.prev_h_dev,
                hc_row_bytes,
                mtp.stream,
            );
            try mtp.enqueue(.phases_graph);
            try mtp.wait();
            try cuda.memory.copyDtoH(
                std.mem.sliceAsBytes(&sel_cells),
                mtp.registerPtr("qsa_sel_cells", 0),
            );
            const dst = trace[(step * n_total_layers + n_backbone_qsa) * top_blocks ..][0..top_blocks];
            for (0..top_blocks) |r| {
                dst[r] = sel_cells[r * kpool] / kpool;
            }
            // Save current backbone `res_hc` as `prev_h` for next step's MTP.
            try cuda.memory.copyDtoDAsync(
                sess.prev_h_dev,
                sess.main_gpu.registerPtr("res_hc", 0),
                hc_row_bytes,
                mtp.stream,
            );
            try mtp.wait();
        }

        cur_tok = next_tok;
        if ((step + 1) % 64 == 0) {
            std.debug.print("trace-qsa: captured {d}/{d} steps\n", .{ step + 1, n_decode });
        }
    }
    const t_dec1 = std.Io.Timestamp.now(io, .awake);
    const dec_ms = @as(f64, @floatFromInt(t_dec0.durationTo(t_dec1).toNanoseconds())) / 1e6;
    std.debug.print("trace-qsa: decoded {d} steps in {d:.1} ms ({d:.1} tok/s with per-layer sync)\n", .{
        n_decode, dec_ms, @as(f64, @floatFromInt(n_decode)) * 1000.0 / @max(1.0, dec_ms),
    });

    // Decode a short preview of generated text to confirm non-degenerate output.
    const preview_text = try sess.tok.decode(gpa, gen_tokens[0..@min(gen_tokens.len, 96)]);
    defer gpa.free(preview_text);
    std.debug.print("trace-qsa: generated preview:\n---\n{s}\n---\n", .{preview_text});

    try writeTraceFile(io, out_path, @intCast(n_decode), @intCast(prompt_ids.len), trace);
    std.debug.print("trace-qsa: wrote {s} ({d} bytes)\n", .{
        out_path, 32 + trace.len * @sizeOf(u32),
    });
}

fn buildLongPrompt(
    gpa: std.mem.Allocator,
    io: std.Io,
    tok: *const tokenizer.Tokenizer,
    target_len: usize,
) Error![]u32 {
    const sources = [_][]const u8{
        "docs/design/architecture.md",
        "src/blocks/qwen4/layer.zig",
        "src/blocks/qwen4/prefill.zig",
        "docs/STATE.md",
    };
    var corpus: std.ArrayList(u8) = .empty;
    defer corpus.deinit(gpa);
    for (sources) |path| {
        const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch continue;
        defer file.close(io);
        var buf: [65536]u8 = undefined;
        try corpus.appendSlice(gpa, "\n// === ");
        try corpus.appendSlice(gpa, path);
        try corpus.appendSlice(gpa, " ===\n");
        while (true) {
            const n = file.readStreaming(io, &.{&buf}) catch return error.ReadFailed;
            if (n == 0) break;
            try corpus.appendSlice(gpa, buf[0..n]);
            if (corpus.items.len >= target_len * 5) break;
        }
        if (corpus.items.len >= target_len * 5) break;
    }

    const prefix_msgs = [_]tokenizer.ChatMessage{
        .{ .role = "system", .content = "You are an expert GPU systems engineer analyzing the neutrino LLM engine." },
    };
    _ = prefix_msgs;

    const raw_doc_ids = tok.encode(gpa, corpus.items, false) catch return error.OutOfMemory;
    defer gpa.free(raw_doc_ids);
    if (raw_doc_ids.len < 2048) return error.PromptTooShort;

    const tail_text =
        "\n\nBased on the documentation and Zig CUDA kernels above, give a detailed technical review of: " ++
        "(1) how QSA sparse top-512 indexing interacts with the Gated DeltaNet layers, " ++
        "(2) the main bottlenecks in prefill vs decode, and " ++
        "(3) concrete recommendations for a two-tier VRAM + host RAM KV cache.";

    const header_msgs = [_]tokenizer.ChatMessage{
        .{ .role = "user", .content = "" },
    };
    const empty_chat = tok.encodeChat(gpa, &header_msgs, .{
        .reasoning_effort = .high,
        .add_generation_prompt = true,
    }) catch return error.OutOfMemory;
    defer gpa.free(empty_chat);

    const tail_ids = tok.encode(gpa, tail_text, false) catch return error.OutOfMemory;
    defer gpa.free(tail_ids);

    // Slice raw_doc_ids so total length hits `target_len`, then decode back to
    // text and wrap cleanly in the chat template.
    const doc_budget = if (target_len > empty_chat.len + tail_ids.len + 16)
        target_len - empty_chat.len - tail_ids.len
    else
        2048;
    const doc_slice_len = @min(raw_doc_ids.len, doc_budget);
    const trimmed_doc = tok.decode(gpa, raw_doc_ids[0..doc_slice_len]) catch return error.OutOfMemory;
    defer gpa.free(trimmed_doc);

    const full_user = try std.mem.concat(gpa, u8, &.{ trimmed_doc, tail_text });
    defer gpa.free(full_user);

    const final_msgs = [_]tokenizer.ChatMessage{
        .{ .role = "user", .content = full_user },
    };
    return tok.encodeChat(gpa, &final_msgs, .{
        .reasoning_effort = .high,
        .add_generation_prompt = true,
    }) catch return error.OutOfMemory;
}

fn writeTraceFile(
    io: std.Io,
    path: []const u8,
    n_steps: u32,
    prompt_len: u32,
    trace: []const u32,
) Error!void {
    if (std.Io.Dir.path.dirname(path)) |dir| {
        std.Io.Dir.cwd().createDirPath(io, dir) catch return error.WriteFailed;
    }
    const file = std.Io.Dir.cwd().createFile(io, path, .{}) catch return error.WriteFailed;
    defer file.close(io);

    const header = [8]u32{
        trace_magic,
        1, // version
        n_steps,
        @intCast(n_total_layers),
        @intCast(top_blocks),
        kpool,
        prompt_len,
        0, // reserved
    };
    var wbuf: [65536]u8 = undefined;
    var fw = file.writer(io, &wbuf);
    fw.interface.writeAll(std.mem.sliceAsBytes(&header)) catch return error.WriteFailed;
    fw.interface.writeAll(std.mem.sliceAsBytes(trace)) catch return error.WriteFailed;
    fw.interface.flush() catch return error.WriteFailed;
}
