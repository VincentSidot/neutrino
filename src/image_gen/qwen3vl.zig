//! Shared ephemeral pure-Zig GPU `Qwen3-VL 8B int8_convrot` condition encoder (`#83` Lot 4).
//!
//! Used identically by both **Qwen-Image-2.1** (base & turbo) and **Ideogram 4.6**:
//! - **0 MiB VRAM and 0 MiB pinned RAM at rest**: `open()` parses the Safetensors header only.
//! - **Zero-VRAM embedding lookup**: reads only the `N_seq` active rows of `embed_tokens`
//!   (`int8_convrot`, `groupsize=256`) directly from disk on CPU and inverts `H_256`
//!   (`H_256^{-1} = H_256`), avoiding a 622 MiB VRAM allocation.
//! - Streams the 36 `int8_convrot` Transformer layers (`6.75 GiB`, skipping `lm_head`)
//!   through a temporary pinned staging buffer into ephemeral VRAM under `vram_ceiling_bytes`
//!   (`22 GiB`), runs fused `RMSNorm + ConvRot-256 + IMMA.16832` + exact FP32 GQA causal
//!   attention, and frees 100% of VRAM before returning.

const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights");
const root = @import("root.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;
const TensorInfo = weights.safetensors.TensorInfo;
const KernelFns = root.KernelFns;

/// Hard card-wide VRAM ceiling (`22 GiB`) matching `AGENTS.md`.
pub const default_vram_ceiling_bytes: u64 = 22 * 1024 * 1024 * 1024;

/// Number of LLM Transformer layers in `Qwen3-VL 8B`.
pub const num_layers: u32 = 36;
/// Hidden dimension of `Qwen3-VL 8B`.
pub const hidden_size: u32 = 4096;
/// MLP SwiGLU intermediate dimension of `Qwen3-VL 8B`.
pub const intermediate_size: u32 = 12288;
/// Number of query attention heads.
pub const num_heads_q: u32 = 32;
/// Number of key/value attention heads (GQA 4:1).
pub const num_heads_kv: u32 = 8;
/// Per-head dimension.
pub const head_dim: u32 = 128;
/// Vocabulary size of `Qwen3-VL 8B`.
pub const vocab_size: u32 = 151936;
/// RoPE base frequency (`5,000,000.0` for `Qwen3-VL 8B`).
pub const rope_theta: f64 = 5_000_000.0;
/// Special `<|im_start|>` token ID used to locate the user-turn crop boundary.
pub const im_start_token_id: u32 = 151644;

/// Errors returned by `Qwen3VlEncoder`.
pub const Error = error{
    InvalidEncoderShape,
    TokenOutOfRange,
    VramLimitExceeded,
    OutOfMemory,
} || cuda.Error || weights.safetensors.Error;

/// Ideogram 4 / 4.6 13-layer tap indices (0-based outputs of `Qwen3-VL 8B` layers).
pub const ideogram4_tap_layers = [_]u32{ 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35 };

/// Conditioning output options for `Qwen3VlEncoder.encodeTokens`.
pub const EncodeOptions = struct {
    /// Drop the system turn (everything before the 2nd `<|im_start|>`, matching `QwenImage21TEModel`).
    crop_system_turn: bool = true,
    /// Apply final `model.norm` (`false` for `Qwen-Image-2.1` & `Ideogram 4.6`, `true` if normalized states requested).
    apply_final_norm: bool = false,
    /// Optional early stop layer count (`num_layers` = all 36 layers; `1` = layer 0 parity debug).
    max_layers: u32 = num_layers,
    /// Optional sorted ascending 0-based layer output indices to tap and interleave into
    /// `[n_tokens, 4096 * tap_layers.len]` (`(seq, 4096, n_taps)` row-major, matching `Ideogram4TEModel`).
    /// Empty slice keeps the default single last-layer output `[n_tokens, 4096]`.
    tap_layers: []const u32 = &.{},
};

/// Result returned by `Qwen3VlEncoder.encodeTokens`.
pub const ConditionResult = struct {
    /// Hidden states `[n_tokens, hidden_dim]` in row-major `f32`.
    hidden: []f32,
    /// Number of conditioning tokens kept after cropping.
    n_tokens: u32,
    /// Feature dimension per token (`4096` normally, `4096 * tap_layers.len` when multi-layer tapped).
    hidden_dim: u32 = hidden_size,

    /// Free the returned hidden state slice.
    pub fn deinit(self: *ConditionResult, gpa: Allocator) void {
        gpa.free(self.hidden);
        self.* = undefined;
    }
};

const LinearI8Offsets = struct {
    w_q: u64,
    w_s: u64,
};

const LayerOffsets = struct {
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    q_proj: LinearI8Offsets,
    k_proj: LinearI8Offsets,
    v_proj: LinearI8Offsets,
    o_proj: LinearI8Offsets,
    gate_proj: LinearI8Offsets,
    up_proj: LinearI8Offsets,
    down_proj: LinearI8Offsets,
};

const CopyOp = struct {
    info: TensorInfo,
    dst_off: u64,
};

const LlmLayout = struct {
    embed_w: TensorInfo,
    embed_s: TensorInfo,
    final_norm: u64,
    layers: [num_layers]LayerOffsets,
    total_bytes: u64,
    ops: []CopyOp,
};

/// Ephemeral GPU `Qwen3-VL 8B int8_convrot` condition encoder (`0 MiB` VRAM at rest).
pub const Qwen3VlEncoder = struct {
    sf: SafetensorsFile,
    layout: LlmLayout,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,

    /// Parse `qwen3vl_8b_int8_convrot.safetensors` header (`0 MiB` VRAM).
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) Error!Qwen3VlEncoder {
        var sf = try SafetensorsFile.open(gpa, io, path);
        errdefer sf.deinit();

        const layout = try buildLlmLayout(gpa, &sf);
        errdefer gpa.free(layout.ops);

        return .{ .sf = sf, .layout = layout };
    }

    /// Free CPU metadata.
    pub fn deinit(self: *Qwen3VlEncoder, gpa: Allocator) void {
        gpa.free(self.layout.ops);
        self.sf.deinit();
        self.* = undefined;
    }

    /// Lookup & dequantize `token_ids` rows from disk (`embed_tokens` `int8_convrot` -> inverse `H_256`).
    pub fn embedTokensCpu(self: *const Qwen3VlEncoder, gpa: Allocator, io: std.Io, token_ids: []const u32) Error![]f32 {
        const n_seq = token_ids.len;
        const out = try gpa.alloc(f32, n_seq * hidden_size);
        errdefer gpa.free(out);

        const file = std.Io.Dir.cwd().openFile(io, self.sf.path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);

        var row_i8: [hidden_size]u8 = undefined;
        var scale_bytes: [4]u8 = undefined;
        const w_base = self.sf.data_offset + self.layout.embed_w.offset;
        const s_base = self.sf.data_offset + self.layout.embed_s.offset;

        for (token_ids, 0..) |tid, ti| {
            if (tid >= vocab_size) return error.TokenOutOfRange;
            const w_off = w_base + @as(u64, tid) * hidden_size;
            const s_off = s_base + @as(u64, tid) * @sizeOf(f32);
            const wn = file.readPositionalAll(io, &row_i8, w_off) catch return error.ReadFailed;
            const sn = file.readPositionalAll(io, &scale_bytes, s_off) catch return error.ReadFailed;
            if (wn != hidden_size or sn != 4) return error.ReadFailed;

            const scale: f32 = @bitCast(std.mem.readInt(u32, &scale_bytes, .little));
            const dst = out[ti * hidden_size ..][0..hidden_size];
            for (0..hidden_size) |c| {
                const q: i8 = @bitCast(row_i8[c]);
                dst[c] = @as(f32, @floatFromInt(q)) * scale;
            }
            // `H_256` is symmetric orthogonal (`H_256^{-1} = H_256`), so apply per 256-group!
            var g: usize = 0;
            while (g < hidden_size) : (g += 256) {
                root.convrot256Cpu(dst[g..][0..256]);
            }
        }
        return out;
    }

    /// Encode `token_ids` through the 36-layer `Qwen3-VL 8B` LLM ephemerally (`0 MiB` VRAM on return).
    pub fn encodeTokens(
        self: *const Qwen3VlEncoder,
        gpa: Allocator,
        io: std.Io,
        fns: *const KernelFns,
        token_ids: []const u32,
        opts: EncodeOptions,
        stream: ?cuda.Stream,
    ) Error!ConditionResult {
        if (token_ids.len == 0) return error.InvalidEncoderShape;
        const n_seq: u32 = @intCast(token_ids.len);
        const n_run_layers: u32 = @min(opts.max_layers, num_layers);

        // 1. CPU embedding lookup (reads only n_seq rows from disk, 0 VRAM for 622 MiB table!).
        const embeds = try self.embedTokensCpu(gpa, io, token_ids);
        defer gpa.free(embeds);

        // 2. Build 1D text RoPE table (theta = 5_000_000, split-half 64 pairs).
        const rope_cs = try buildTextRopeTable(gpa, n_seq);
        defer gpa.free(rope_cs);

        // 3. Allocate ephemeral weights + scratch arena under 22 GiB ceiling.
        const w_bytes = alignUp(self.layout.total_bytes, 256);
        const sc_layout = ScratchLayout.init(n_seq);
        const total_vram = w_bytes + sc_layout.total_bytes;
        try checkVramCeiling(self.vram_ceiling_bytes, total_vram);

        const arena = try cuda.memory.alloc(total_vram);
        defer cuda.memory.free(arena) catch |err| std.log.warn("qwen3vl arena free failed: {t}", .{err});

        const w_dev = arena;
        const sc_dev = arena + w_bytes;
        try uploadWeightsDirect(&self.sf, io, self.layout.ops, w_dev);

        const x_dev = sc_dev + sc_layout.off_x;
        const q_dev = sc_dev + sc_layout.off_q;
        const k_dev = sc_dev + sc_layout.off_k;
        const v_dev = sc_dev + sc_layout.off_v;
        const ao_dev = sc_dev + sc_layout.off_ao;
        const gate_dev = sc_dev + sc_layout.off_gate;
        const up_dev = sc_dev + sc_layout.off_up;
        const xq_dev = sc_dev + sc_layout.off_xq;
        const xs_dev = sc_dev + sc_layout.off_xs;
        const rope_dev = sc_dev + sc_layout.off_rope;

        try cuda.memory.copyHtoD(x_dev, std.mem.sliceAsBytes(embeds));
        try cuda.memory.copyHtoD(rope_dev, std.mem.sliceAsBytes(rope_cs));

        // Optional crop offset before 2nd `<|im_start|>` (QwenImage21TEModel).
        var drop: usize = 0;
        if (opts.crop_system_turn) {
            var seen: u32 = 0;
            for (token_ids, 0..) |tid, i| {
                if (tid == im_start_token_id) {
                    seen += 1;
                    if (seen == 2) {
                        drop = i;
                        break;
                    }
                }
            }
        }
        const keep_tokens: u32 = n_seq - @as(u32, @intCast(drop));
        const src_off = @as(u64, drop) * hidden_size * @sizeOf(f32);

        const n_taps: usize = opts.tap_layers.len;
        const out_dim: u32 = if (n_taps > 0) hidden_size * @as(u32, @intCast(n_taps)) else hidden_size;
        const out = try gpa.alloc(f32, @as(usize, keep_tokens) * out_dim);
        errdefer gpa.free(out);
        const tap_scratch: ?[]f32 = if (n_taps > 0) try gpa.alloc(f32, @as(usize, keep_tokens) * hidden_size) else null;
        defer if (tap_scratch) |ts| gpa.free(ts);
        var next_tap: usize = 0;

        // 4. Execute Transformer layers (`0 .. n_run_layers`).
        for (0..n_run_layers) |li| {
            const ly = self.layout.layers[li];

            // Pre-attention RMSNorm + ConvRot-256 + INT8 quant
            try cuda.launch(fns.llm_rms_convrot, .{
                .grid = .{ .x = n_seq },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ x_dev, w_dev + ly.in_norm, xq_dev, xs_dev, hidden_size });

            // Q, K, V projections (`IMMA.16832`)
            try launchGemmI8(fns, xq_dev, xs_dev, w_dev, ly.q_proj, 0, q_dev, n_seq, hidden_size, hidden_size, 0, stream);
            try launchGemmI8(fns, xq_dev, xs_dev, w_dev, ly.k_proj, 0, k_dev, n_seq, num_heads_kv * head_dim, hidden_size, 0, stream);
            try launchGemmI8(fns, xq_dev, xs_dev, w_dev, ly.v_proj, 0, v_dev, n_seq, num_heads_kv * head_dim, hidden_size, 0, stream);

            // Q/K RMSNorm + split-half RoPE
            try cuda.launch(fns.llm_rms_rope_half, .{
                .grid = .{ .x = n_seq, .y = num_heads_q },
                .block = .{ .x = 32 },
                .stream = stream,
            }, .{ q_dev, w_dev + ly.q_norm, rope_dev, num_heads_q });
            try cuda.launch(fns.llm_rms_rope_half, .{
                .grid = .{ .x = n_seq, .y = num_heads_kv },
                .block = .{ .x = 32 },
                .stream = stream,
            }, .{ k_dev, w_dev + ly.k_norm, rope_dev, num_heads_kv });

            // Exact FP32 causal GQA attention
            try cuda.launch(fns.llm_causal_attn_gqa, .{
                .grid = .{ .x = n_seq, .y = num_heads_q },
                .block = .{ .x = 32 },
                .stream = stream,
            }, .{ q_dev, k_dev, v_dev, ao_dev, num_heads_q, num_heads_kv });

            // O projection + ungated residual add (`epilogue = 2`, in-place on `x_dev`)
            try fns.launchConvrotLinear(
                ao_dev,
                xq_dev,
                xs_dev,
                w_dev + ly.o_proj.w_q,
                w_dev + ly.o_proj.w_s,
                x_dev,
                0,
                0,
                x_dev,
                n_seq,
                hidden_size,
                hidden_size,
                0,
                2,
                stream,
            );

            // Post-attention RMSNorm + ConvRot-256 + INT8 quant
            try cuda.launch(fns.llm_rms_convrot, .{
                .grid = .{ .x = n_seq },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ x_dev, w_dev + ly.post_norm, xq_dev, xs_dev, hidden_size });

            // SwiGLU MLP: gate_proj & up_proj -> fused SiLU*up + ConvRot-256 -> down_proj + residual!
            try launchGemmI8(fns, xq_dev, xs_dev, w_dev, ly.gate_proj, 0, gate_dev, n_seq, intermediate_size, hidden_size, 0, stream);
            try launchGemmI8(fns, xq_dev, xs_dev, w_dev, ly.up_proj, 0, up_dev, n_seq, intermediate_size, hidden_size, 0, stream);

            try cuda.launch(fns.llm_swiglu_sep_convrot, .{
                .grid = .{ .x = n_seq },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ gate_dev, up_dev, xq_dev, xs_dev, intermediate_size });

            try launchGemmI8(fns, xq_dev, xs_dev, w_dev, ly.down_proj, x_dev, x_dev, n_seq, hidden_size, intermediate_size, 2, stream);

            // Capture multi-layer tap if requested (Ideogram 4 / 4.6: permute (n_taps, seq, 4096) -> (seq, 4096, n_taps)).
            if (next_tap < n_taps and opts.tap_layers[next_tap] == li) {
                if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
                const tmp = tap_scratch.?;
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(tmp), x_dev + src_off);
                for (0..keep_tokens) |ti| {
                    const src_row = tmp[ti * hidden_size ..][0..hidden_size];
                    const dst_base = ti * @as(usize, out_dim);
                    for (0..hidden_size) |c| {
                        out[dst_base + c * n_taps + next_tap] = src_row[c];
                    }
                }
                next_tap += 1;
            }
        }

        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();

        if (n_taps == 0) {
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), x_dev + src_off);

            if (opts.apply_final_norm) {
                // Apply CPU RMSNorm using `model.norm.weight` if requested.
                var norm_bf16: [hidden_size]u16 = undefined;
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&norm_bf16), w_dev + self.layout.final_norm);
                for (0..keep_tokens) |ti| {
                    const row = out[ti * hidden_size ..][0..hidden_size];
                    var ss: f64 = 0.0;
                    for (row) |v| ss += @as(f64, v) * @as(f64, v);
                    const inv_rms: f32 = @floatCast(1.0 / @sqrt(ss / @as(f64, hidden_size) + 1e-6));
                    for (0..hidden_size) |c| {
                        const w: f32 = @bitCast(@as(u32, norm_bf16[c]) << 16);
                        row[c] = row[c] * inv_rms * w;
                    }
                }
            }
        }

        return .{ .hidden = out, .n_tokens = keep_tokens, .hidden_dim = out_dim };
    }
};

// ============================================================================
// Helpers
// ============================================================================

const ScratchLayout = struct {
    off_x: u64,
    off_q: u64,
    off_k: u64,
    off_v: u64,
    off_ao: u64,
    off_gate: u64,
    off_up: u64,
    off_xq: u64,
    off_xs: u64,
    off_rope: u64,
    total_bytes: u64,

    fn init(n_seq: u32) ScratchLayout {
        const ns: u64 = n_seq;
        var cur: u64 = 0;
        const off_x = bump(&cur, ns * hidden_size * @sizeOf(f32));
        const off_q = bump(&cur, ns * hidden_size * @sizeOf(f32));
        const off_k = bump(&cur, ns * (num_heads_kv * head_dim) * @sizeOf(f32));
        const off_v = bump(&cur, ns * (num_heads_kv * head_dim) * @sizeOf(f32));
        const off_ao = bump(&cur, ns * hidden_size * @sizeOf(f32));
        const off_gate = bump(&cur, ns * intermediate_size * @sizeOf(f32));
        const off_up = bump(&cur, ns * intermediate_size * @sizeOf(f32));
        const off_xq = bump(&cur, ns * intermediate_size);
        const off_xs = bump(&cur, ns * @sizeOf(f32));
        const off_rope = bump(&cur, ns * 128 * @sizeOf(f32));
        return .{
            .off_x = off_x,
            .off_q = off_q,
            .off_k = off_k,
            .off_v = off_v,
            .off_ao = off_ao,
            .off_gate = off_gate,
            .off_up = off_up,
            .off_xq = off_xq,
            .off_xs = off_xs,
            .off_rope = off_rope,
            .total_bytes = cur,
        };
    }

    fn bump(cur: *u64, bytes: u64) u64 {
        const off = cur.*;
        cur.* = alignUp(off + @max(bytes, 256), 256);
        return off;
    }
};

fn launchGemmI8(
    fns: *const KernelFns,
    xq: DevicePtr,
    xs: DevicePtr,
    w_dev: DevicePtr,
    lin: LinearI8Offsets,
    residual: DevicePtr,
    out: DevicePtr,
    n_rows: u32,
    m_cols: u32,
    k_dim: u32,
    epilogue: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    try cuda.launch(fns.convrot_gemm_int8, .{
        .grid = .{ .x = (m_cols + 127) / 128, .y = (n_rows + 63) / 64 },
        .block = .{ .x = 256 },
        .stream = stream,
    }, .{
        xq,
        xs,
        w_dev + lin.w_q,
        w_dev + lin.w_s,
        residual,
        @as(DevicePtr, 0),
        @as(DevicePtr, 0),
        out,
        n_rows,
        m_cols,
        k_dim,
        @as(u32, 0),
        epilogue,
    });
}

fn buildTextRopeTable(gpa: Allocator, n_seq: u32) error{OutOfMemory}![]f32 {
    const out = try gpa.alloc(f32, @as(usize, n_seq) * 128);
    const log_theta = @log(rope_theta);
    var inv_freq: [64]f64 = undefined;
    for (0..64) |j| {
        inv_freq[j] = @exp(-log_theta * (@as(f64, @floatFromInt(2 * j)) / @as(f64, head_dim)));
    }
    for (0..n_seq) |p| {
        const pf: f64 = @floatFromInt(p);
        const base = p * 128;
        for (0..64) |j| {
            const ang = pf * inv_freq[j];
            out[base + j * 2 + 0] = @floatCast(@cos(ang));
            out[base + j * 2 + 1] = @floatCast(@sin(ang));
        }
    }
    return out;
}

const LayoutBuilder = struct {
    sf: *const SafetensorsFile,
    gpa: Allocator,
    ops: std.ArrayList(CopyOp) = .empty,
    cur: u64 = 0,

    fn deinit(self: *LayoutBuilder) void {
        self.ops.deinit(self.gpa);
    }

    fn addRaw(self: *LayoutBuilder, name: []const u8, expected_dtype: weights.safetensors.DType, expected_bytes: u64) Error!u64 {
        const info = try self.sf.get(name);
        if (info.dtype != expected_dtype or info.byte_len != expected_bytes) return error.InvalidEncoderShape;
        const off = alignUp(self.cur, 256);
        self.cur = alignUp(off + info.byte_len, 256);
        try self.ops.append(self.gpa, .{ .info = info, .dst_off = off });
        return off;
    }

    fn addLinearI8(self: *LayoutBuilder, prefix: []const u8, m_cols: u64, k_dim: u64) Error!LinearI8Offsets {
        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        const wn = std.mem.print(&b0, "{s}.weight", .{prefix}) catch return error.InvalidEncoderShape;
        const sn = std.mem.print(&b1, "{s}.weight_scale", .{prefix}) catch return error.InvalidEncoderShape;
        const w_q = try self.addRaw(wn, .i8, m_cols * k_dim);
        const w_s = try self.addRaw(sn, .f32, m_cols * @sizeOf(f32));
        return .{ .w_q = w_q, .w_s = w_s };
    }
};

fn buildLlmLayout(gpa: Allocator, sf: *const SafetensorsFile) Error!LlmLayout {
    const embed_w = try sf.get("model.embed_tokens.weight");
    const embed_s = try sf.get("model.embed_tokens.weight_scale");
    if (embed_w.dtype != .i8 or embed_w.byte_len != @as(u64, vocab_size) * hidden_size) return error.InvalidEncoderShape;
    if (embed_s.dtype != .f32 or embed_s.byte_len != @as(u64, vocab_size) * @sizeOf(f32)) return error.InvalidEncoderShape;

    var b: LayoutBuilder = .{ .sf = sf, .gpa = gpa };
    errdefer b.deinit();

    const final_norm = try b.addRaw("model.norm.weight", .bf16, hidden_size * 2);

    var layers: [num_layers]LayerOffsets = undefined;
    var pbuf: [128]u8 = undefined;
    for (0..num_layers) |li| {
        const in_norm = try b.addRaw(std.mem.print(&pbuf, "model.layers.{d}.input_layernorm.weight", .{li}) catch return error.InvalidEncoderShape, .bf16, hidden_size * 2);
        const post_norm = try b.addRaw(std.mem.print(&pbuf, "model.layers.{d}.post_attention_layernorm.weight", .{li}) catch return error.InvalidEncoderShape, .bf16, hidden_size * 2);
        const q_norm = try b.addRaw(std.mem.print(&pbuf, "model.layers.{d}.self_attn.q_norm.weight", .{li}) catch return error.InvalidEncoderShape, .bf16, head_dim * 2);
        const k_norm = try b.addRaw(std.mem.print(&pbuf, "model.layers.{d}.self_attn.k_norm.weight", .{li}) catch return error.InvalidEncoderShape, .bf16, head_dim * 2);

        const q_proj = try b.addLinearI8(std.mem.print(&pbuf, "model.layers.{d}.self_attn.q_proj", .{li}) catch return error.InvalidEncoderShape, hidden_size, hidden_size);
        const k_proj = try b.addLinearI8(std.mem.print(&pbuf, "model.layers.{d}.self_attn.k_proj", .{li}) catch return error.InvalidEncoderShape, num_heads_kv * head_dim, hidden_size);
        const v_proj = try b.addLinearI8(std.mem.print(&pbuf, "model.layers.{d}.self_attn.v_proj", .{li}) catch return error.InvalidEncoderShape, num_heads_kv * head_dim, hidden_size);
        const o_proj = try b.addLinearI8(std.mem.print(&pbuf, "model.layers.{d}.self_attn.o_proj", .{li}) catch return error.InvalidEncoderShape, hidden_size, hidden_size);
        const gate_proj = try b.addLinearI8(std.mem.print(&pbuf, "model.layers.{d}.mlp.gate_proj", .{li}) catch return error.InvalidEncoderShape, intermediate_size, hidden_size);
        const up_proj = try b.addLinearI8(std.mem.print(&pbuf, "model.layers.{d}.mlp.up_proj", .{li}) catch return error.InvalidEncoderShape, intermediate_size, hidden_size);
        const down_proj = try b.addLinearI8(std.mem.print(&pbuf, "model.layers.{d}.mlp.down_proj", .{li}) catch return error.InvalidEncoderShape, hidden_size, intermediate_size);

        layers[li] = .{
            .in_norm = in_norm,
            .post_norm = post_norm,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .o_proj = o_proj,
            .gate_proj = gate_proj,
            .up_proj = up_proj,
            .down_proj = down_proj,
        };
    }

    return .{
        .embed_w = embed_w,
        .embed_s = embed_s,
        .final_norm = final_norm,
        .layers = layers,
        .total_bytes = b.cur,
        .ops = try b.ops.toOwnedSlice(gpa),
    };
}

fn uploadWeightsDirect(sf: *const SafetensorsFile, io: std.Io, ops: []const CopyOp, w_dev: DevicePtr) Error!void {
    const file = std.Io.Dir.cwd().openFile(io, sf.path, .{ .mode = .read_only }) catch return error.OpenFailed;
    defer file.close(io);

    var max_len: u64 = 0;
    for (ops) |op| {
        if (op.info.byte_len > max_len) max_len = op.info.byte_len;
    }
    const stage = try cuda.memory.hostAlloc(@intCast(max_len), .{});
    defer cuda.memory.freeHost(stage) catch |err| std.log.warn("qwen3vl stage freeHost failed: {t}", .{err});

    for (ops) |op| {
        const slice = stage[0..@intCast(op.info.byte_len)];
        try sf.readTensorInto(io, file, op.info, slice);
        try cuda.memory.copyHtoD(w_dev + op.dst_off, slice);
    }
}

fn checkVramCeiling(ceiling: u64, need_bytes: u64) Error!void {
    const mi = try cuda.memInfo();
    const used: u64 = mi.total - mi.free;
    if (used + need_bytes > ceiling) return error.VramLimitExceeded;
}

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}
