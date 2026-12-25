//! Training-free LaTER: Latent-Then-Explicit Test-Time Reasoning (`#99`, arXiv:2605.07315).
//!
//! Performs bounded continuous latent exploration directly inside `phases_graph`
//! via existing external-embedding injection (`flag_ext_embd` + `ext_embd_sentinel`,
//! zero GPU kernel changes, zero PTX diff):
//! - Projects step-t logits back into input embedding space via probability-weighted
//!   top-K soft embedding `e_t = sum_{i=1..K} p_i * E[v_i]` (and matching convex-combination
//!   soft PLE `ple_t = sum p_i * PLE[v_i]` for Qwen4) so continuous states stay strictly
//!   in-distribution with zero distribution shift.
//! - Monitors top-K Shannon entropy `H(p)` and model-native stop-token probes
//!   (`P(</think>)`, `P(eos)`) to switch cleanly from latent exploration to explicit
//!   CoT verification (+ MTP) while preserving the latent GDN + QSA KV cache.
//! - Completely lazy (`0` RAM, `0` file handles, `0` latency overhead when `latent_steps == 0`).

const std = @import("std");
const dflash = @import("dflash");
const quant = @import("quant");
const weights = @import("weights");
const common = @import("common.zig");

const Allocator = std.mem.Allocator;
const shared_later = dflash.serve_hooks.later;

/// Maximum top-K vocabulary entries mixed into a single continuous soft token.
pub const max_top_k: usize = shared_later.max_top_k;

/// Per-request training-free LaTER configuration (`#99`, canonical `dflash.serve_hooks.later.Config`, `#162`).
pub const Config = shared_later.Config;

/// Result of analyzing one step's logits for a LaTER latent transition (`#162`).
pub const StepDecision = shared_later.StepDecision;

/// Errors returned by `TokenEmbdReader`.
pub const Error = weights.gguf.ParseFileError || std.Io.File.ReadPositionalError || error{
    MissingTensor,
    InvalidShape,
    UnsupportedFormat,
    RowOutOfRange,
};

/// Lazy host-side reader for `token_embd.weight` directly from the GGUF file.
/// Reads only the `K` active top-K rows per latent step (`<= 45 KiB` total) via
/// `pread` without allocating extra VRAM or copying the 350 MiB table to RAM.
pub const TokenEmbdReader = struct {
    file: std.Io.File,
    tensor_start: u64,
    d_model: u32,
    vocab: u32,
    row_bytes: u64,
    format: quant.Format,
    raw_buf: []u8,
    f32_buf: []f32,

    /// Opens `model_path` and locates `token_embd.weight`.
    pub fn open(gpa: Allocator, io: std.Io, model_path: []const u8) Error!TokenEmbdReader {
        var diag: weights.gguf.Diagnostic = .{};
        var header = try weights.gguf.parseFile(gpa, io, .cwd(), model_path, &diag);
        defer header.deinit();

        const tensor = header.findTensor("token_embd.weight") orelse return error.MissingTensor;
        if (tensor.shape.len != 2) return error.InvalidShape;
        const d_model = std.math.cast(u32, tensor.shape[0]) orelse return error.InvalidShape;
        const vocab = std.math.cast(u32, tensor.shape[1]) orelse return error.InvalidShape;
        if (d_model == 0 or vocab == 0) return error.InvalidShape;
        switch (tensor.format) {
            .q5_k, .q4_k, .q8_0, .f16, .f32 => {},
            else => return error.UnsupportedFormat,
        }

        const file = try std.Io.Dir.cwd().openFile(io, model_path, .{});
        errdefer file.close(io);
        const row_bytes = tensor.format.bytesFor(d_model);
        const raw_buf = try gpa.alloc(u8, @intCast(row_bytes));
        errdefer gpa.free(raw_buf);
        const f32_buf = try gpa.alloc(f32, d_model);
        errdefer gpa.free(f32_buf);

        return .{
            .file = file,
            .tensor_start = header.data_offset + tensor.offset,
            .d_model = d_model,
            .vocab = vocab,
            .row_bytes = row_bytes,
            .format = tensor.format,
            .raw_buf = raw_buf,
            .f32_buf = f32_buf,
        };
    }

    /// Closes the GGUF file handle and releases reusable scratch buffers.
    pub fn deinit(self: *TokenEmbdReader, gpa: Allocator, io: std.Io) void {
        self.file.close(io);
        gpa.free(self.raw_buf);
        gpa.free(self.f32_buf);
    }

    /// Reads and dequantizes embedding row `token_id` into `self.f32_buf`.
    pub fn readRow(self: *TokenEmbdReader, io: std.Io, token_id: u32) Error![]const f32 {
        if (token_id >= self.vocab) return error.RowOutOfRange;
        const off = self.tensor_start + @as(u64, token_id) * self.row_bytes;
        _ = try self.file.readPositionalAll(io, self.raw_buf, off);
        switch (self.format) {
            .q5_k => quant.k_quants.dequantizeQ5(self.raw_buf, self.f32_buf),
            .q4_k => quant.k_quants.dequantizeQ4(self.raw_buf, self.f32_buf),
            .q8_0 => quant.q8_0.dequantize(self.raw_buf, self.f32_buf),
            .f16 => {
                const src = std.mem.bytesAsSlice(f16, self.raw_buf);
                for (self.f32_buf, src) |*dst, v| dst.* = @floatCast(v);
            },
            .f32 => {
                const src = std.mem.bytesAsSlice(f32, self.raw_buf);
                @memcpy(self.f32_buf, src);
            },
            else => return error.UnsupportedFormat,
        }
        return self.f32_buf;
    }
};

/// Top-K softmax summary extracted from raw vocabulary logits.
pub const TopKStats = struct {
    k: usize,
    ids: [max_top_k]u32 = @splat(0),
    probs: [max_top_k]f32 = @splat(0),
    entropy: f32 = 0.0,
    stop_prob: f32 = 0.0,
};

/// Extracts top-K token IDs, temperature-scaled probabilities, Shannon entropy, and
/// stop-token probability (`</think>` / `eos`) via shared `dflash.sampling` + `dflash.serve_hooks` (`#162`).
pub fn extractTopK(
    logits: []const f32,
    k_req: u32,
    temp: f32,
    think_end_id: ?u32,
    eos_id: ?u32,
) TopKStats {
    const k: usize = @max(@as(usize, 1), @min(@as(usize, k_req), @min(max_top_k, logits.len)));
    var ids: [max_top_k]u32 = @splat(0);
    var vals: [max_top_k]f32 = @splat(-std.math.inf(f32));
    dflash.sampling.extractTopK(logits, k, ids[0..k], vals[0..k]);

    const extra_stop: [2]?f32 = .{
        if (think_end_id) |sid| (if (sid < logits.len) logits[sid] else null) else null,
        if (eos_id) |sid| (if (sid < logits.len) logits[sid] else null) else null,
    };
    var probs: [max_top_k]f32 = @splat(0);
    const dec = shared_later.analyzeTopK(
        ids[0..k],
        vals[0..k],
        .{ .top_k = @intCast(k), .temp = temp },
        think_end_id,
        eos_id,
        extra_stop,
        &probs,
    );

    return .{
        .k = dec.effective_k,
        .ids = ids,
        .probs = probs,
        .entropy = dec.entropy,
        .stop_prob = dec.stop_prob,
    };
}

/// Evaluates stopping criteria and, when continuing latent exploration, synthesizes
/// the continuous soft input embedding `out_embd` (and optional soft PLE `out_ple`).
pub fn synthesizeSoftStep(
    io: std.Io,
    reader: *TokenEmbdReader,
    logits: []const f32,
    cfg: Config,
    think_end_id: ?u32,
    eos_id: ?u32,
    ple_opt: ?*common.PleSource,
    history_with_slot: []u32,
    pos: usize,
    out_embd: []f32,
    out_ple: ?[]f32,
) (Error || common.Error)!StepDecision {
    const tk = extractTopK(logits, cfg.top_k, cfg.temp, think_end_id, eos_id);
    if (cfg.min_entropy > 0.0 and tk.entropy < cfg.min_entropy) {
        return .{
            .continue_latent = false,
            .exit_reason = .low_entropy,
            .entropy = tk.entropy,
            .stop_prob = tk.stop_prob,
            .top1 = tk.ids[0],
            .effective_k = tk.k,
        };
    }
    if (tk.stop_prob >= cfg.stop_prob) {
        return .{
            .continue_latent = false,
            .exit_reason = .stop_token,
            .entropy = tk.entropy,
            .stop_prob = tk.stop_prob,
            .top1 = tk.ids[0],
            .effective_k = tk.k,
        };
    }

    @memset(out_embd, 0.0);
    for (0..tk.k) |i| {
        const p = tk.probs[i];
        if (p < 1e-4) break;
        const row = try reader.readRow(io, tk.ids[i]);
        for (out_embd, row) |*dst, v| dst.* += p * v;
    }

    if (ple_opt) |ple| {
        if (out_ple) |ple_dst| {
            @memset(ple_dst, 0.0);
            const ple_k = @min(tk.k, 4);
            var sum_p: f32 = 0.0;
            for (0..ple_k) |i| sum_p += tk.probs[i];
            if (sum_p <= 0.0) sum_p = 1.0;
            for (0..ple_k) |i| {
                const w = tk.probs[i] / sum_p;
                if (w < 1e-4) break;
                history_with_slot[pos] = tk.ids[i];
                const pv = try ple.gather(io, history_with_slot, pos);
                for (ple_dst, pv) |*dst, v| dst.* += w * v;
            }
            history_with_slot[pos] = tk.ids[0];
        }
    }

    return .{
        .continue_latent = true,
        .exit_reason = .budget_reached,
        .entropy = tk.entropy,
        .stop_prob = tk.stop_prob,
        .top1 = tk.ids[0],
        .effective_k = tk.k,
    };
}

test "extractTopK computes sorted probs, Shannon entropy, and stop_prob accurately" {
    var logits: [64]f32 = @splat(-10.0);
    logits[5] = 4.0;
    logits[12] = 4.0;
    logits[30] = 2.0; // think_end_id

    const tk = extractTopK(&logits, 8, 1.0, 30, 63);
    try std.testing.expectEqual(@as(usize, 8), tk.k);
    try std.testing.expect(tk.ids[0] == 5 or tk.ids[0] == 12);
    try std.testing.expect(tk.probs[0] > 0.4 and tk.probs[0] < 0.5);
    // Two dominant tokens + one smaller token -> entropy around ln(2)+ ≈ 0.85 nats.
    try std.testing.expect(tk.entropy > 0.65 and tk.entropy < 1.05);
    try std.testing.expect(tk.stop_prob > 0.04 and tk.stop_prob < 0.12);

    // Collapsed distribution -> entropy near 0 triggers early exit.
    var sharp: [64]f32 = @splat(-10.0);
    sharp[7] = 10.0;
    const tk_sharp = extractTopK(&sharp, 8, 1.0, 30, 63);
    try std.testing.expectEqual(@as(u32, 7), tk_sharp.ids[0]);
    try std.testing.expect(tk_sharp.entropy < 0.01);
}
