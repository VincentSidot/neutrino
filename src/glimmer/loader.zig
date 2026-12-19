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
    MmapFailed,
    OutOfMemory,
} || cfg_mod.ConfigError || weights.gguf.ParseFileError || cuda.transfer.UploadError || cuda.Error || weights.lora.Error;

/// Options controlling weight residency during `planLayoutWithOptions` / `GlimmerWeights.loadWithOptions`.
pub const LoadOptions = struct {
    /// Keep untied `token_embd.weight` (`~721 MiB`) host-mmap'd instead of uploading to VRAM.
    /// Automatically ignored if `output.weight` is absent (`tied_lm_head`).
    host_token_embd: bool = false,
};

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
    /// `true` if `token_embd.weight` is kept host-mmap'd (`token_embd.dev_ptr == 0`, saves `~721 MiB` VRAM).
    host_token_embd: bool,
    /// Absolute byte offset of `token_embd.weight` in the GGUF file (for host mmap lookup).
    token_embd_file_off: u64,

    /// Releases the span list allocated by `planLayout`.
    pub fn deinit(self: *LayoutPlan, gpa: Allocator) void {
        gpa.free(self.spans);
        self.* = undefined;
    }
};

/// GPU-resident Muse-Glimmer-1.5-30B weights backed by one contiguous CUDA allocation
/// (plus an optional zero-VRAM read-only host `mmap` for `token_embd.weight`).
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
    /// Backing read-only `mmap` for host-resident `token_embd.weight` (`null` when resident on GPU).
    host_embd_mmap: ?[]align(std.heap.page_size_min) const u8 = null,
    /// Slice inside `host_embd_mmap` pointing directly to `token_embd.weight` payload bytes.
    host_embd_bytes: []const u8 = &.{},

    /// Loads all Muse-Glimmer weights from `gguf_path` directly into GPU VRAM,
    /// checking `used_vram + total_vram_bytes <= vram_ceiling_bytes` before allocation.
    pub fn load(
        gpa: Allocator,
        io: std.Io,
        gguf_path: []const u8,
        vram_ceiling_bytes: u64,
    ) Error!GlimmerWeights {
        return loadWithOptions(gpa, io, gguf_path, vram_ceiling_bytes, .{});
    }

    /// Loads Muse-Glimmer weights from `gguf_path` with explicit `LoadOptions` (e.g. `host_token_embd`).
    pub fn loadWithOptions(
        gpa: Allocator,
        io: std.Io,
        gguf_path: []const u8,
        vram_ceiling_bytes: u64,
        opts: LoadOptions,
    ) Error!GlimmerWeights {
        var diag: weights.gguf.Diagnostic = .{};
        var header = try parseGgufPath(gpa, io, gguf_path, &diag);
        defer header.deinit();

        var plan = try planLayoutWithOptions(gpa, &header, opts);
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

        var host_mmap: ?[]align(std.heap.page_size_min) const u8 = null;
        var host_bytes: []const u8 = &.{};
        if (plan.host_token_embd) {
            const mapped = try mmapFileSpanReadOnly(io, gguf_path, plan.token_embd_file_off, plan.token_embd.bytes);
            host_mmap = mapped.mapping;
            host_bytes = mapped.slice;
        }
        errdefer if (host_mmap) |m| unmapReadOnly(m);

        var out: GlimmerWeights = .{
            .cfg = plan.cfg,
            .arena_ptr = arena_ptr,
            .vram_bytes = plan.total_vram_bytes,
            .tensor_count = plan.tensor_count,
            .tied_lm_head = plan.tied_lm_head,
            .token_embd = if (plan.host_token_embd) plan.token_embd else rebaseWeight(plan.token_embd, arena_ptr),
            .output = rebaseWeight(plan.output, arena_ptr),
            .output_norm = rebaseNorm(plan.output_norm, arena_ptr),
            .layers = plan.layers,
            .host_embd_mmap = host_mmap,
            .host_embd_bytes = host_bytes,
        };
        for (0..out.cfg.num_layers) |i| {
            rebaseLayer(&out.layers[i], arena_ptr);
        }

        log.info("loaded Muse-Glimmer GGUF: {d} layers, {d} GPU tensors, {d:.2} MiB VRAM (host_embd={any})", .{
            out.cfg.num_layers,
            out.tensor_count,
            @as(f64, @floatFromInt(out.vram_bytes)) / (1024.0 * 1024.0),
            plan.host_token_embd,
        });
        return out;
    }

    /// Returns `true` when `token_embd.weight` is served from zero-VRAM host `mmap`.
    pub fn isHostTokenEmbd(self: *const GlimmerWeights) bool {
        return self.host_embd_mmap != null;
    }

    /// Dequantizes one token embedding row (`token_id`) from host-mmap'd `token_embd.weight`
    /// into `dst[0..hidden_size]`, optionally applying Muse-Glimmer's weightless FP32 `embed_norm`.
    /// Exact bit-compatible twin of `glimmerEmbedLookupQ4K` / `glimmerEmbedLookupGeneric` (`< 5 us`).
    pub fn dequantHostTokenEmbed(
        self: *const GlimmerWeights,
        token_id: u32,
        apply_norm: bool,
        eps: f32,
        dst: []f32,
    ) void {
        const h: usize = self.cfg.hidden_size;
        std.debug.assert(self.host_embd_bytes.len > 0);
        std.debug.assert(dst.len >= h);
        const tid: usize = @min(token_id, self.cfg.vocab_size - 1);
        const out = dst[0..h];

        var sq_sum: f64 = 0.0;
        switch (self.token_embd.format) {
            .q4_k => {
                const n_blocks: usize = h / 256;
                const row_bytes: usize = n_blocks * 144;
                const row = self.host_embd_bytes[tid * row_bytes ..][0..row_bytes];
                for (0..n_blocks) |blk| {
                    const bp = row[blk * 144 ..][0..144];
                    const d_super: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
                    const dmin_super: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[2..4], .little))));
                    const scales = bp[4..16];
                    const qs = bp[16..144];

                    var sc: [8]f32 = undefined;
                    var mn: [8]f32 = undefined;
                    for (0..4) |j| {
                        sc[j] = d_super * @as(f32, @floatFromInt(scales[j] & 63));
                        mn[j] = dmin_super * @as(f32, @floatFromInt(scales[j + 4] & 63));
                    }
                    for (4..8) |j| {
                        const s_code: u8 = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
                        const m_code: u8 = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
                        sc[j] = d_super * @as(f32, @floatFromInt(s_code));
                        mn[j] = dmin_super * @as(f32, @floatFromInt(m_code));
                    }

                    for (0..4) |p| {
                        const d_lo = sc[p * 2];
                        const m_lo = mn[p * 2];
                        const d_hi = sc[p * 2 + 1];
                        const m_hi = mn[p * 2 + 1];
                        const q_chunk = qs[p * 32 ..][0..32];
                        const base_lo = blk * 256 + p * 64;
                        const base_hi = base_lo + 32;
                        for (0..32) |i| {
                            const b = q_chunk[i];
                            const v_lo: f32 = d_lo * @as(f32, @floatFromInt(b & 0x0f)) - m_lo;
                            const v_hi: f32 = d_hi * @as(f32, @floatFromInt(b >> 4)) - m_hi;
                            out[base_lo + i] = v_lo;
                            out[base_hi + i] = v_hi;
                            sq_sum += @as(f64, v_lo) * @as(f64, v_lo) + @as(f64, v_hi) * @as(f64, v_hi);
                        }
                    }
                }
            },
            .f16 => {
                const row = self.host_embd_bytes[tid * h * 2 ..][0 .. h * 2];
                for (0..h) |i| {
                    const bits = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
                    const v: f32 = @floatCast(@as(f16, @bitCast(bits)));
                    out[i] = v;
                    sq_sum += @as(f64, v) * @as(f64, v);
                }
            },
            .bf16 => {
                const row = self.host_embd_bytes[tid * h * 2 ..][0 .. h * 2];
                for (0..h) |i| {
                    const bits = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
                    const v: f32 = @bitCast(@as(u32, bits) << 16);
                    out[i] = v;
                    sq_sum += @as(f64, v) * @as(f64, v);
                }
            },
            .f32 => {
                const row = self.host_embd_bytes[tid * h * 4 ..][0 .. h * 4];
                for (0..h) |i| {
                    const bits = std.mem.readInt(u32, row[i * 4 ..][0..4], .little);
                    const v: f32 = @bitCast(bits);
                    out[i] = v;
                    sq_sum += @as(f64, v) * @as(f64, v);
                }
            },
            else => unreachable,
        }

        if (apply_norm) {
            const mean_sq: f64 = sq_sum / @as(f64, @floatFromInt(h));
            const rstd: f32 = @floatCast(1.0 / @sqrt(mean_sq + @as(f64, eps)));
            for (out) |*v| v.* *= rstd;
        }
    }

    /// Frees the GPU weight arena and unmaps any host-resident `token_embd.weight`.
    pub fn deinit(self: *GlimmerWeights) void {
        if (self.host_embd_mmap) |m| {
            unmapReadOnly(m);
            self.host_embd_mmap = null;
            self.host_embd_bytes = &.{};
        }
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
    return planLayoutWithOptions(gpa, header, .{});
}

/// Computes the GPU arena layout with explicit `LoadOptions` (e.g. `host_token_embd`).
pub fn planLayoutWithOptions(
    gpa: Allocator,
    header: *const weights.gguf.Header,
    opts: LoadOptions,
) Error!LayoutPlan {
    const cfg = try GlimmerConfig.fromGgufHeader(header);

    var spans_list: std.ArrayList(cuda.transfer.FileSpan) = .empty;
    errdefer spans_list.deinit(gpa);
    try spans_list.ensureTotalCapacity(gpa, 3 + @as(usize, cfg.num_layers) * 14);

    var cursor: u64 = 0;
    var payload: u64 = 0;

    const tok_t = findRequired(header, &.{"token_embd.weight"}) orelse return error.MissingTensor;
    const out_t_opt = findOptional(header, &.{"output.weight"});
    const tied_lm_head = (out_t_opt == null);
    const use_host_embd = opts.host_token_embd and !tied_lm_head and switch (tok_t.format) {
        .q4_k, .f16, .bf16, .f32 => true,
        else => false,
    };
    const token_embd_file_off: u64 = header.data_offset + tok_t.offset;

    const token_embd: WeightTensor = if (use_host_embd) blk: {
        if (tok_t.shape.len != 2 or tok_t.shape[0] != cfg.hidden_size or tok_t.shape[1] != cfg.vocab_size) {
            return error.TensorShapeMismatch;
        }
        break :blk .{
            .dev_ptr = 0,
            .format = tok_t.format,
            .cols = cfg.hidden_size,
            .rows = cfg.vocab_size,
            .bytes = tok_t.bytes,
        };
    } else try placeWeight(gpa, &spans_list, header.data_offset, tok_t, cfg.hidden_size, cfg.vocab_size, &cursor, &payload);

    const output = if (out_t_opt) |out_t|
        try placeWeight(gpa, &spans_list, header.data_offset, out_t, cfg.hidden_size, cfg.vocab_size, &cursor, &payload)
    else
        token_embd;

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
        .host_token_embd = use_host_embd,
        .token_embd_file_off = token_embd_file_off,
    };
}

const MappedSpan = struct {
    mapping: []align(std.heap.page_size_min) const u8,
    slice: []const u8,
};

fn mmapFileSpanReadOnly(io: std.Io, path: []const u8, file_off: u64, n_bytes: u64) Error!MappedSpan {
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.MmapFailed;
    defer file.close(io);

    const page: u64 = std.heap.page_size_min;
    const aligned_off: u64 = file_off & ~(page - 1);
    const delta: usize = @intCast(file_off - aligned_off);
    const map_len: usize = @intCast(@as(u64, delta) + n_bytes);
    const mapped = std.posix.mmap(
        null,
        map_len,
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        file.handle,
        @intCast(aligned_off),
    ) catch return error.MmapFailed;
    // Advise random access since token lookups touch sparse rows across the 202k vocab.
    std.posix.madvise(mapped.ptr, mapped.len, std.posix.MADV.RANDOM) catch |err| {
        log.debug("glimmer madvise(RANDOM) skipped: {t}", .{err});
    };
    return .{
        .mapping = mapped,
        .slice = mapped[delta..][0..@intCast(n_bytes)],
    };
}

fn unmapReadOnly(mapping: []align(std.heap.page_size_min) const u8) void {
    std.posix.madvise(@constCast(mapping.ptr), mapping.len, std.posix.MADV.DONTNEED) catch |err| {
        log.debug("glimmer madvise(DONTNEED) skipped: {t}", .{err});
    };
    std.posix.munmap(mapping);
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

// ============================================================================
// Runtime FP16 LoRA Arena (`#153`)
// ============================================================================

/// One GPU-resident FP16 LoRA factor pair (`A: [rank, in_dim]`, `B_T: [rank, out_dim]`).
pub const RuntimeLoraSlot = struct {
    a_dev: DevicePtr = 0,
    b_t_dev: DevicePtr = 0,
    rank: u32 = 0,
    /// `alpha / r` (or `alpha / sqrt(r)` for rsLoRA); multiplied by dynamic `user_scale` at launch.
    base_scale: f32 = 0.0,
};

/// Per-layer runtime FP16 LoRA slots across all 7 linear projections of a Muse-Glimmer layer.
pub const LayerLoraSlots = struct {
    attn_q: RuntimeLoraSlot = .{},
    attn_k: RuntimeLoraSlot = .{},
    attn_v: RuntimeLoraSlot = .{},
    attn_output: RuntimeLoraSlot = .{},
    ffn_gate: RuntimeLoraSlot = .{},
    ffn_up: RuntimeLoraSlot = .{},
    ffn_down: RuntimeLoraSlot = .{},

    /// Returns `true` if any pre-attention projection (`Q/K/V`) has an attached LoRA adapter.
    pub fn hasAttnIn(self: LayerLoraSlots) bool {
        return self.attn_q.rank > 0 or self.attn_k.rank > 0 or self.attn_v.rank > 0;
    }

    /// Returns `true` if any pre-FFN projection (`gate/up`) has an attached LoRA adapter.
    pub fn hasFfnIn(self: LayerLoraSlots) bool {
        return self.ffn_gate.rank > 0 or self.ffn_up.rank > 0;
    }
};

/// Contiguous GPU FP16 LoRA weight slab (`~29.7 MiB` for 104 `r=8` Muse-Glimmer adapters),
/// preserving base `Q4_K` QAT weights untouched while supporting dynamic runtime scaling.
pub const RuntimeLoraArena = struct {
    arena_ptr: DevicePtr,
    vram_bytes: u64,
    max_rank: u32,
    matched_count: usize,
    layers: [cfg_mod.max_layers]LayerLoraSlots,

    /// Loads a PEFT or GGUF LoRA adapter, verifies 100% target matching (`0 unmatched`),
    /// checks the VRAM safety ceiling, packs `(A, B^T)` into FP16, and uploads to GPU.
    pub fn load(
        gpa: Allocator,
        io: std.Io,
        lora_path: []const u8,
        cfg: *const GlimmerConfig,
        vram_ceiling_bytes: u64,
    ) Error!RuntimeLoraArena {
        var adapter = try weights.lora.LoraAdapter.open(gpa, io, lora_path);
        defer adapter.deinit();
        var tracker = try weights.lora.MatchTracker.init(gpa, &adapter);
        defer tracker.deinit();

        const h = cfg.hidden_size;
        const qd = cfg.qDim();
        const kvd = cfg.kvDim();
        const inter = cfg.intermediate_size;

        const TargetSpec = struct {
            suffix: []const u8,
            in_dim: u32,
            out_dim: u32,
            field: enum { attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down },
        };
        const targets = [_]TargetSpec{
            .{ .suffix = "attn_q.weight", .in_dim = h, .out_dim = qd, .field = .attn_q },
            .{ .suffix = "attn_k.weight", .in_dim = h, .out_dim = kvd, .field = .attn_k },
            .{ .suffix = "attn_v.weight", .in_dim = h, .out_dim = kvd, .field = .attn_v },
            .{ .suffix = "attn_output.weight", .in_dim = qd, .out_dim = h, .field = .attn_output },
            .{ .suffix = "ffn_gate.weight", .in_dim = h, .out_dim = inter, .field = .ffn_gate },
            .{ .suffix = "ffn_up.weight", .in_dim = h, .out_dim = inter, .field = .ffn_up },
            .{ .suffix = "ffn_down.weight", .in_dim = inter, .out_dim = h, .field = .ffn_down },
        };

        const PendingUpload = struct {
            pair: *const weights.lora.LoraPair,
            a_off: u64,
            b_t_off: u64,
        };
        var uploads: std.ArrayList(PendingUpload) = .empty;
        defer uploads.deinit(gpa);

        var layers: [cfg_mod.max_layers]LayerLoraSlots = @splat(.{});
        var cursor: u64 = 0;
        var max_rank: u32 = 0;
        var name_buf: [96]u8 = undefined;

        for (0..cfg.num_layers) |li| {
            for (targets) |t| {
                const key = std.mem.print(&name_buf, "blk.{d}.{s}", .{ li, t.suffix }) catch return error.InvalidAdapter;
                const pair = tracker.take(key) orelse continue;
                if (pair.in_dim != t.in_dim or pair.out_dim != t.out_dim) {
                    return error.ShapeMismatch;
                }
                const a_off = std.mem.alignForward(u64, cursor, tensor_alignment);
                const a_bytes: u64 = @as(u64, pair.rank) * @as(u64, pair.in_dim) * 2;
                cursor = a_off + a_bytes;

                const b_t_off = std.mem.alignForward(u64, cursor, tensor_alignment);
                const b_bytes: u64 = @as(u64, pair.rank) * @as(u64, pair.out_dim) * 2;
                cursor = b_t_off + b_bytes;

                if (pair.rank > max_rank) max_rank = pair.rank;
                try uploads.append(gpa, .{ .pair = pair, .a_off = a_off, .b_t_off = b_t_off });

                const slot: RuntimeLoraSlot = .{
                    .a_dev = a_off,
                    .b_t_dev = b_t_off,
                    .rank = pair.rank,
                    .base_scale = pair.effectiveScale(1.0),
                };
                switch (t.field) {
                    .attn_q => layers[li].attn_q = slot,
                    .attn_k => layers[li].attn_k = slot,
                    .attn_v => layers[li].attn_v = slot,
                    .attn_output => layers[li].attn_output = slot,
                    .ffn_gate => layers[li].ffn_gate = slot,
                    .ffn_up => layers[li].ffn_up = slot,
                    .ffn_down => layers[li].ffn_down = slot,
                }
            }
        }

        // Fail fast BEFORE GPU allocation if any adapter tensor was left unmatched.
        try tracker.verifyAllMatched("muse-glimmer");

        const total_bytes = std.mem.alignForward(u64, cursor, tensor_alignment);
        if (total_bytes == 0 or max_rank == 0) return error.InvalidAdapter;
        try cuda.transfer.checkVramCeiling(vram_ceiling_bytes, total_bytes);

        const host_stage = try gpa.alloc(u8, @intCast(total_bytes));
        defer gpa.free(host_stage);
        @memset(host_stage, 0);

        for (uploads.items) |u| {
            const p = u.pair;
            const r_count: usize = p.rank;
            const in_d: usize = p.in_dim;
            const out_d: usize = p.out_dim;

            const a_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, host_stage[@intCast(u.a_off)..][0 .. r_count * in_d * 2]));
            for (0..r_count) |r| {
                for (0..in_d) |k| {
                    const v: f16 = @floatCast(p.readA(r, k));
                    a_dst[r * in_d + k] = @bitCast(v);
                }
            }

            // Pre-transpose `B [out_dim, rank]` -> `B_T [rank, out_dim]` FP16 for coalesced GPU adds.
            const b_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, host_stage[@intCast(u.b_t_off)..][0 .. r_count * out_d * 2]));
            for (0..out_d) |o| {
                for (0..r_count) |r| {
                    const v: f16 = @floatCast(p.readB(o, r));
                    b_dst[r * out_d + o] = @bitCast(v);
                }
            }
        }

        const arena_ptr = try cuda.memory.alloc(@intCast(total_bytes));
        errdefer cuda.memory.free(arena_ptr) catch |err| log.warn("glimmer lora arena free: {t}", .{err});
        try cuda.memory.copyHtoD(arena_ptr, host_stage);

        for (0..cfg.num_layers) |li| {
            rebaseLoraSlot(&layers[li].attn_q, arena_ptr);
            rebaseLoraSlot(&layers[li].attn_k, arena_ptr);
            rebaseLoraSlot(&layers[li].attn_v, arena_ptr);
            rebaseLoraSlot(&layers[li].attn_output, arena_ptr);
            rebaseLoraSlot(&layers[li].ffn_gate, arena_ptr);
            rebaseLoraSlot(&layers[li].ffn_up, arena_ptr);
            rebaseLoraSlot(&layers[li].ffn_down, arena_ptr);
        }

        log.info("LoRA (muse-glimmer): loaded {d}/{d} runtime FP16 adapters (max_rank={d}, {d:.1} MiB VRAM)", .{
            uploads.items.len,
            adapter.pairs.len,
            max_rank,
            @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0),
        });

        return .{
            .arena_ptr = arena_ptr,
            .vram_bytes = total_bytes,
            .max_rank = max_rank,
            .matched_count = uploads.items.len,
            .layers = layers,
        };
    }

    /// Releases the GPU FP16 LoRA slab.
    pub fn deinit(self: *RuntimeLoraArena) void {
        if (self.arena_ptr != 0) {
            cuda.memory.free(self.arena_ptr) catch |err| log.warn("glimmer lora arena free: {t}", .{err});
        }
        self.* = undefined;
    }
};

fn rebaseLoraSlot(slot: *RuntimeLoraSlot, base: DevicePtr) void {
    if (slot.rank > 0) {
        slot.a_dev += base;
        slot.b_t_dev += base;
    }
}
