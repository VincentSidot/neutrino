//! GGUF weight loader for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! Maps `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (731 tensors, `~14.60 GiB` total)
//! straight into a single 256-byte-aligned GPU VRAM arena via
//! `cuda.transfer.uploadFileSpans` (`32 MiB` double-buffered async H2D streaming)
//! with a strict `<= 22 GiB` VRAM safety guard (`cuda.transfer.checkVramCeiling`).
//!
//! Supports `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, and `F32` weights
//! verbatim with zero CPU repacking overhead.

const std = @import("std");
const log = std.log.scoped(.glimmer);
const cuda = @import("cuda");
const weights = @import("weights");
const quant = @import("quant");
const model = @import("model");
const cfg_mod = @import("config.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const GlimmerConfig = cfg_mod.GlimmerConfig;

/// Device pointer alignment for every tensor inside the VRAM weight arena (`256 B`).
pub const tensor_alignment: u64 = 256;

/// Errors returned by `GlimmerWeights` planning and GPU loading.
pub const Error = error{
    MissingTensor,
    UnsupportedTensorFormat,
    TensorShapeMismatch,
    VramLimitExceeded,
    OutOfMemory,
} || cfg_mod.ConfigError || weights.gguf.ParseFileError || cuda.transfer.UploadError || cuda.Error;

/// One linear weight tensor resident in GPU VRAM.
pub const WeightTensor = struct {
    /// Device virtual address (`0` if absent/optional).
    dev_ptr: DevicePtr = 0,
    /// GGML quantization format (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`).
    format: quant.Format = .q4_k,
    /// Input column dimension (`shape[0]` in GGUF).
    cols: u32 = 0,
    /// Output row dimension (`shape[1]` in GGUF).
    rows: u32 = 0,
    /// Exact byte size on disk and in VRAM.
    bytes: u64 = 0,
};

/// One F32 1D norm vector resident in GPU VRAM (or `0` when absent/weightless).
pub const NormTensor = struct {
    dev_ptr: DevicePtr = 0,
    format: quant.Format = .f32,
    len: u32 = 0,
    bytes: u64 = 0,
};

/// All device pointers for one Muse-Glimmer decoder layer `blk.{i}`.
pub const LayerWeights = struct {
    attn_norm: NormTensor = .{},
    attn_q: WeightTensor = .{},
    attn_k: WeightTensor = .{},
    attn_v: WeightTensor = .{},
    attn_gate: WeightTensor = .{},
    attn_output: WeightTensor = .{},
    /// Optional per-head Q norm scale (`128 F32`, all `3.87` in official GGUF).
    attn_q_norm: NormTensor = .{},
    /// Optional per-head K norm scale (`128 F32`, all `1.0` in official GGUF).
    attn_k_norm: NormTensor = .{},
    post_attention_norm: NormTensor = .{},
    ffn_norm: NormTensor = .{},
    ffn_gate: WeightTensor = .{},
    ffn_up: WeightTensor = .{},
    ffn_down: WeightTensor = .{},
    post_ffw_norm: NormTensor = .{},
};

/// Planned GPU-free tensor layout produced by `planLayout` (testable without CUDA).
pub const LayoutPlan = struct {
    cfg: GlimmerConfig,
    /// Total 256-byte-aligned VRAM arena size in bytes.
    total_vram_bytes: u64,
    /// Total raw tensor payload bytes read from the GGUF file.
    payload_bytes: u64,
    /// Number of tensors mapped from the GGUF header.
    tensor_count: usize,
    /// Ordered file-to-device copy spans (`dev_off` relative to arena base).
    spans: []cuda.transfer.FileSpan,
    /// Relative device offsets (`dev_ptr` fields hold `dev_off` until rebased onto `arena_ptr`).
    token_embd: WeightTensor,
    output: WeightTensor,
    output_norm: NormTensor,
    layers: [cfg_mod.max_layers]LayerWeights,
    /// `true` if `output.weight` was absent and tied to `token_embd.weight`.
    tied_lm_head: bool,

    /// Releases the span list allocated by `planLayout`.
    pub fn deinit(self: *LayoutPlan, gpa: Allocator) void {
        gpa.free(self.spans);
        self.* = undefined;
    }
};

/// GPU-resident Muse-Glimmer-1.5-30B weights backed by one contiguous CUDA allocation.
pub const GlimmerWeights = struct {
    cfg: GlimmerConfig,
    arena_ptr: DevicePtr,
    vram_bytes: u64,
    tensor_count: usize,
    tied_lm_head: bool,
    token_embd: WeightTensor,
    output: WeightTensor,
    output_norm: NormTensor,
    layers: [cfg_mod.max_layers]LayerWeights,

    /// Loads all Muse-Glimmer weights from `gguf_path` directly into GPU VRAM,
    /// checking `used_vram + total_vram_bytes <= vram_ceiling_bytes` before allocation.
    pub fn load(
        gpa: Allocator,
        io: std.Io,
        gguf_path: []const u8,
        vram_ceiling_bytes: u64,
    ) Error!GlimmerWeights {
        var diag: weights.gguf.Diagnostic = .{};
        var header = try parseGgufPath(gpa, io, gguf_path, &diag);
        defer header.deinit();

        var plan = try planLayout(gpa, &header);
        defer plan.deinit(gpa);

        try cuda.transfer.checkVramCeiling(vram_ceiling_bytes, plan.total_vram_bytes);

        const arena_ptr = try cuda.memory.alloc(@intCast(plan.total_vram_bytes));
        errdefer cuda.memory.free(arena_ptr) catch |err| {
            log.warn("glimmer weights free after upload failure: {t}", .{err});
        };

        try cuda.transfer.uploadFileSpans(
            io,
            gguf_path,
            plan.spans,
            arena_ptr,
            cuda.transfer.default_stage_bytes,
        );

        var out: GlimmerWeights = .{
            .cfg = plan.cfg,
            .arena_ptr = arena_ptr,
            .vram_bytes = plan.total_vram_bytes,
            .tensor_count = plan.tensor_count,
            .tied_lm_head = plan.tied_lm_head,
            .token_embd = rebaseWeight(plan.token_embd, arena_ptr),
            .output = rebaseWeight(plan.output, arena_ptr),
            .output_norm = rebaseNorm(plan.output_norm, arena_ptr),
            .layers = plan.layers,
        };
        for (0..out.cfg.num_layers) |i| {
            rebaseLayer(&out.layers[i], arena_ptr);
        }

        log.info("loaded Muse-Glimmer GGUF: {d} layers, {d} tensors, {d:.2} MiB VRAM", .{
            out.cfg.num_layers,
            out.tensor_count,
            @as(f64, @floatFromInt(out.vram_bytes)) / (1024.0 * 1024.0),
        });
        return out;
    }

    /// Frees the GPU weight arena.
    pub fn deinit(self: *GlimmerWeights) void {
        if (self.arena_ptr != 0) {
            cuda.memory.free(self.arena_ptr) catch |err| {
                log.warn("glimmer weights deinit cuda free failed: {t}", .{err});
            };
            self.arena_ptr = 0;
        }
        self.* = undefined;
    }
};

/// Parses a GGUF header from either an absolute or cwd-relative path.
pub fn parseGgufPath(
    gpa: Allocator,
    io: std.Io,
    path: []const u8,
    diag: ?*weights.gguf.Diagnostic,
) weights.gguf.ParseFileError!weights.gguf.Header {
    if (std.Io.Dir.path.isAbsolute(path)) {
        const dir_path = std.Io.Dir.path.dirname(path) orelse "/";
        const base = std.Io.Dir.path.basename(path);
        var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
        defer dir.close(io);
        return weights.gguf.parseFile(gpa, io, dir, base, diag);
    }
    return weights.gguf.parseFile(gpa, io, std.Io.Dir.cwd(), path, diag);
}

/// Computes the complete GPU arena layout and file copy spans from a parsed GGUF header
/// without touching CUDA (used both by `GlimmerWeights.load` and CPU unit tests).
pub fn planLayout(gpa: Allocator, header: *const weights.gguf.Header) Error!LayoutPlan {
    const cfg = try GlimmerConfig.fromGgufHeader(header);

    var spans_list: std.ArrayList(cuda.transfer.FileSpan) = .empty;
    errdefer spans_list.deinit(gpa);
    try spans_list.ensureTotalCapacity(gpa, 3 + @as(usize, cfg.num_layers) * 14);

    var cursor: u64 = 0;
    var payload: u64 = 0;

    const tok_t = findRequired(header, &.{"token_embd.weight"}) orelse return error.MissingTensor;
    const token_embd = try placeWeight(gpa, &spans_list, header.data_offset, tok_t, cfg.hidden_size, cfg.vocab_size, &cursor, &payload);

    var tied_lm_head = false;
    const output = if (findOptional(header, &.{"output.weight"})) |out_t|
        try placeWeight(gpa, &spans_list, header.data_offset, out_t, cfg.hidden_size, cfg.vocab_size, &cursor, &payload)
    else blk: {
        tied_lm_head = true;
        break :blk token_embd;
    };

    const out_norm_t = findRequired(header, &.{"output_norm.weight"}) orelse return error.MissingTensor;
    const output_norm = try placeNorm(gpa, &spans_list, header.data_offset, out_norm_t, cfg.hidden_size, &cursor, &payload);

    var layers: [cfg_mod.max_layers]LayerWeights = @splat(.{});
    var name_buf: [96]u8 = undefined;
    var alt_buf: [96]u8 = undefined;

    for (0..cfg.num_layers) |i| {
        const lw = &layers[i];

        const an = findLayerRequired(header, &name_buf, i, "attn_norm.weight") orelse return error.MissingTensor;
        lw.attn_norm = try placeNorm(gpa, &spans_list, header.data_offset, an, cfg.hidden_size, &cursor, &payload);

        const aq = findLayerRequired(header, &name_buf, i, "attn_q.weight") orelse return error.MissingTensor;
        lw.attn_q = try placeWeight(gpa, &spans_list, header.data_offset, aq, cfg.hidden_size, cfg.qDim(), &cursor, &payload);

        const ak = findLayerRequired(header, &name_buf, i, "attn_k.weight") orelse return error.MissingTensor;
        lw.attn_k = try placeWeight(gpa, &spans_list, header.data_offset, ak, cfg.hidden_size, cfg.kvDim(), &cursor, &payload);

        const av = findLayerRequired(header, &name_buf, i, "attn_v.weight") orelse return error.MissingTensor;
        lw.attn_v = try placeWeight(gpa, &spans_list, header.data_offset, av, cfg.hidden_size, cfg.kvDim(), &cursor, &payload);

        const ag = findLayerRequired(header, &name_buf, i, "attn_gate.weight") orelse
            findLayerRequired(header, &alt_buf, i, "attn_output_gate.weight") orelse return error.MissingTensor;
        lw.attn_gate = try placeWeight(gpa, &spans_list, header.data_offset, ag, cfg.hidden_size, cfg.qDim(), &cursor, &payload);

        const ao = findLayerRequired(header, &name_buf, i, "attn_output.weight") orelse return error.MissingTensor;
        lw.attn_output = try placeWeight(gpa, &spans_list, header.data_offset, ao, cfg.qDim(), cfg.hidden_size, &cursor, &payload);

        if (findLayerRequired(header, &name_buf, i, "attn_q_norm.weight")) |qn| {
            lw.attn_q_norm = try placeNorm(gpa, &spans_list, header.data_offset, qn, cfg.head_dim, &cursor, &payload);
        }
        if (findLayerRequired(header, &name_buf, i, "attn_k_norm.weight")) |kn| {
            lw.attn_k_norm = try placeNorm(gpa, &spans_list, header.data_offset, kn, cfg.head_dim, &cursor, &payload);
        }

        const pan = findLayerRequired(header, &name_buf, i, "post_attention_norm.weight") orelse
            findLayerRequired(header, &alt_buf, i, "post_attn_norm.weight") orelse return error.MissingTensor;
        lw.post_attention_norm = try placeNorm(gpa, &spans_list, header.data_offset, pan, cfg.hidden_size, &cursor, &payload);

        const fn_t = findLayerRequired(header, &name_buf, i, "ffn_norm.weight") orelse return error.MissingTensor;
        lw.ffn_norm = try placeNorm(gpa, &spans_list, header.data_offset, fn_t, cfg.hidden_size, &cursor, &payload);

        const fg = findLayerRequired(header, &name_buf, i, "ffn_gate.weight") orelse return error.MissingTensor;
        lw.ffn_gate = try placeWeight(gpa, &spans_list, header.data_offset, fg, cfg.hidden_size, cfg.intermediate_size, &cursor, &payload);

        const fu = findLayerRequired(header, &name_buf, i, "ffn_up.weight") orelse return error.MissingTensor;
        lw.ffn_up = try placeWeight(gpa, &spans_list, header.data_offset, fu, cfg.hidden_size, cfg.intermediate_size, &cursor, &payload);

        const fd = findLayerRequired(header, &name_buf, i, "ffn_down.weight") orelse return error.MissingTensor;
        lw.ffn_down = try placeWeight(gpa, &spans_list, header.data_offset, fd, cfg.intermediate_size, cfg.hidden_size, &cursor, &payload);

        const pfn = findLayerRequired(header, &name_buf, i, "post_ffw_norm.weight") orelse
            findLayerRequired(header, &alt_buf, i, "post_ffn_norm.weight") orelse return error.MissingTensor;
        lw.post_ffw_norm = try placeNorm(gpa, &spans_list, header.data_offset, pfn, cfg.hidden_size, &cursor, &payload);
    }

    const total_vram = std.mem.alignForward(u64, cursor, tensor_alignment);
    const spans = try spans_list.toOwnedSlice(gpa);

    return .{
        .cfg = cfg,
        .total_vram_bytes = total_vram,
        .payload_bytes = payload,
        .tensor_count = spans.len,
        .spans = spans,
        .token_embd = token_embd,
        .output = output,
        .output_norm = output_norm,
        .layers = layers,
        .tied_lm_head = tied_lm_head,
    };
}

fn isSupportedMatrixFormat(fmt: quant.Format) bool {
    return switch (fmt) {
        .q4_k, .q5_k, .q6_k, .q8_0, .f16, .bf16, .f32 => true,
        else => false,
    };
}

fn isSupportedNormFormat(fmt: quant.Format) bool {
    return switch (fmt) {
        .f32, .f16, .bf16 => true,
        else => false,
    };
}

fn findOptional(header: *const weights.gguf.Header, names: []const []const u8) ?model.profile.Tensor {
    for (names) |name| {
        if (header.findTensor(name)) |t| return t;
    }
    return null;
}

fn findRequired(header: *const weights.gguf.Header, names: []const []const u8) ?model.profile.Tensor {
    return findOptional(header, names);
}

fn findLayerRequired(
    header: *const weights.gguf.Header,
    buf: *[96]u8,
    layer: usize,
    suffix: []const u8,
) ?model.profile.Tensor {
    const name = std.mem.print(buf, "blk.{d}.{s}", .{ layer, suffix }) catch return null;
    return header.findTensor(name);
}

fn placeWeight(
    gpa: Allocator,
    spans: *std.ArrayList(cuda.transfer.FileSpan),
    data_offset: u64,
    tensor: model.profile.Tensor,
    expected_cols: u32,
    expected_rows: u32,
    cursor: *u64,
    payload: *u64,
) Error!WeightTensor {
    if (!isSupportedMatrixFormat(tensor.format)) return error.UnsupportedTensorFormat;
    if (tensor.shape.len != 2 or tensor.shape[0] != expected_cols or tensor.shape[1] != expected_rows) {
        return error.TensorShapeMismatch;
    }
    const dev_off = std.mem.alignForward(u64, cursor.*, tensor_alignment);
    try spans.append(gpa, .{
        .file_off = data_offset + tensor.offset,
        .dev_off = dev_off,
        .n_bytes = tensor.bytes,
    });
    cursor.* = dev_off + tensor.bytes;
    payload.* += tensor.bytes;
    return .{
        .dev_ptr = dev_off,
        .format = tensor.format,
        .cols = expected_cols,
        .rows = expected_rows,
        .bytes = tensor.bytes,
    };
}

fn placeNorm(
    gpa: Allocator,
    spans: *std.ArrayList(cuda.transfer.FileSpan),
    data_offset: u64,
    tensor: model.profile.Tensor,
    expected_len: u32,
    cursor: *u64,
    payload: *u64,
) Error!NormTensor {
    if (!isSupportedNormFormat(tensor.format)) return error.UnsupportedTensorFormat;
    if (tensor.shape.len != 1 or tensor.shape[0] != expected_len) {
        return error.TensorShapeMismatch;
    }
    const dev_off = std.mem.alignForward(u64, cursor.*, tensor_alignment);
    try spans.append(gpa, .{
        .file_off = data_offset + tensor.offset,
        .dev_off = dev_off,
        .n_bytes = tensor.bytes,
    });
    cursor.* = dev_off + tensor.bytes;
    payload.* += tensor.bytes;
    return .{
        .dev_ptr = dev_off,
        .format = tensor.format,
        .len = expected_len,
        .bytes = tensor.bytes,
    };
}

fn rebaseWeight(t: WeightTensor, base: DevicePtr) WeightTensor {
    var r = t;
    if (r.bytes > 0) r.dev_ptr += base;
    return r;
}

fn rebaseNorm(t: NormTensor, base: DevicePtr) NormTensor {
    var r = t;
    if (r.bytes > 0) r.dev_ptr += base;
    return r;
}

fn rebaseLayer(lw: *LayerWeights, base: DevicePtr) void {
    lw.attn_norm = rebaseNorm(lw.attn_norm, base);
    lw.attn_q = rebaseWeight(lw.attn_q, base);
    lw.attn_k = rebaseWeight(lw.attn_k, base);
    lw.attn_v = rebaseWeight(lw.attn_v, base);
    lw.attn_gate = rebaseWeight(lw.attn_gate, base);
    lw.attn_output = rebaseWeight(lw.attn_output, base);
    lw.attn_q_norm = rebaseNorm(lw.attn_q_norm, base);
    lw.attn_k_norm = rebaseNorm(lw.attn_k_norm, base);
    lw.post_attention_norm = rebaseNorm(lw.post_attention_norm, base);
    lw.ffn_norm = rebaseNorm(lw.ffn_norm, base);
    lw.ffn_gate = rebaseWeight(lw.ffn_gate, base);
    lw.ffn_up = rebaseWeight(lw.ffn_up, base);
    lw.ffn_down = rebaseWeight(lw.ffn_down, base);
    lw.post_ffw_norm = rebaseNorm(lw.post_ffw_norm, base);
}
