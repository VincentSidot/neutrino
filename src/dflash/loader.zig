//! Checkpoint loader & GPU weight uploader for `DFlash2DraftModel` (`#150`).
//!
//! Supports ALL THREE real DFlash-2 checkpoint layouts with zero-VRAM host `mmap`
//! for `candidate_selector.{predecessor,successor}_codebook`:
//!   1. **Safetensors BF16** (NemoChonk-Nano-95B-A7B-DFlash2, Qwen4-35B-A3B-DFlash2):
//!      streams `BF16 -> Q8_0` or `BF16 -> Q4_0` onto GPU via
//!      `weights.safetensors_loader.QuantPool` (`#127`).
//!   2. **GGUF QAT INT4 (`Q4_K`)** (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`):
//!      uploads native `Q4_K` matrices verbatim (zero re-quantization loss),
//!      streams `BF16` conv/selector projections -> `Q8_0` or `Q4_0`, and binds
//!      `selector_{predecessor,successor}.weight` directly from host `mmap`.
//!
//! All host-only inspection/validation routines (`HostCheckpoint`) have zero
//! CUDA dependency so CPU unit tests run cleanly without `libcuda`.

const std = @import("std");
const builtin = @import("builtin");
const log = std.log.scoped(.dflash);
const cuda = @import("cuda");
const weights = @import("weights");
const quant = @import("quant");
const config_mod = @import("config.zig");
const selector_mod = @import("selector.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const DFlashConfig = config_mod.DFlashConfig;
const CodebookView = selector_mod.CodebookView;
const SafetensorsLoader = weights.safetensors_loader.SafetensorsLoader;
const QuantPool = weights.safetensors_loader.QuantPool;

/// Errors returned while opening, validating, or uploading a DFlash-2 checkpoint.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    MmapFailed,
    InvalidConfig,
    InvalidCheckpoint,
    TensorNotFound,
    ShapeMismatch,
    UnsupportedDType,
    VramLimitExceeded,
    OutOfMemory,
} || config_mod.Error || weights.safetensors_loader.Error || cuda.Error;

/// On-GPU linear projection storage format.
pub const WeightFormat = enum {
    /// Block-32 symmetric `Q8_0` (`K + (K/32)*2` B/row, `IMMA.16832` Tensor Core GEMM).
    q8_0,
    /// Compact symmetric split-8 `Q4_0` (`K/2 + (K/32)*2` B/row, `dp4a` GEMM).
    q4_0,
    /// Native GGUF `Q4_K` (`(K/256)*144` B/row, exact QAT INT4 `dp4a` GEMM).
    q4_k,

    /// Returns device byte size of a `[rows, cols]` matrix in this format.
    pub fn matrixBytes(self: WeightFormat, rows: usize, cols: usize) usize {
        return switch (self) {
            .q8_0 => rows * weights.safetensors_loader.q8RowBytes(cols),
            .q4_0 => rows * weights.safetensors_loader.q4RowBytes(cols),
            .q4_k => rows * (cols / 256) * 144,
        };
    }
};

/// On-disk archive format of a DFlash-2 checkpoint.
pub const CheckpointFormat = enum {
    /// HuggingFace Safetensors directory or `.safetensors` file + `config.json`.
    safetensors,
    /// Single-file GGUF archive (`general.architecture = "dflash"`).
    gguf,
};

/// Read-only memory-mapped DFlash-2 checkpoint on host (`0 MiB` VRAM, `0 MiB` pinned RAM).
pub const HostCheckpoint = struct {
    gpa: Allocator,
    /// Parsed & validated model configuration.
    config: DFlashConfig,
    /// Detected archive format (`safetensors` or `gguf`).
    format: CheckpointFormat,
    /// Open Safetensors loader when `format == .safetensors`.
    st_loader: ?SafetensorsLoader = null,
    /// Parsed GGUF header when `format == .gguf`.
    gguf_header: ?weights.gguf.Header = null,
    /// Read-only `MAP.SHARED` mapping of the GGUF file when `format == .gguf`.
    gguf_mmap: ?[]align(std.heap.page_size_min) const u8 = null,
    /// Zero-copy host `mmap` view of `predecessor` & `successor` selector codebooks.
    codebooks: CodebookView,

    /// Opens a DFlash-2 checkpoint from either a `.gguf` path, a `.safetensors`
    /// file, or a HuggingFace snapshot directory containing `config.json` and
    /// `model.safetensors`.
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) Error!HostCheckpoint {
        if (std.mem.endsWith(u8, path, ".gguf")) {
            return openGguf(gpa, io, path);
        }
        return openSafetensors(gpa, io, path);
    }

    fn openSafetensors(gpa: Allocator, io: std.Io, path: []const u8) Error!HostCheckpoint {
        const cfg_path = if (std.mem.endsWith(u8, path, ".safetensors") or std.mem.endsWith(u8, path, ".index.json")) blk: {
            const dir = std.Io.Dir.path.dirname(path) orelse ".";
            break :blk try gpa.print("{s}/config.json", .{dir});
        } else blk: {
            const trimmed = if (path.len > 1) std.mem.trimEnd(u8, path, "/") else path;
            break :blk try gpa.print("{s}/config.json", .{trimmed});
        };
        defer gpa.free(cfg_path);

        const cfg = try DFlashConfig.loadFromFile(gpa, io, cfg_path);
        var st = try SafetensorsLoader.open(gpa, io, path);
        errdefer st.deinit();

        const pred_ts = st.getTensor("candidate_selector.predecessor_codebook") catch return error.TensorNotFound;
        const succ_ts = st.getTensor("candidate_selector.successor_codebook") catch return error.TensorNotFound;
        if (pred_ts.info.dtype != .bf16 or succ_ts.info.dtype != .bf16) return error.UnsupportedDType;

        const cb: CodebookView = .{
            .predecessor_bf16 = pred_ts.bytes,
            .successor_bf16 = succ_ts.bytes,
            .vocab_size = cfg.vocab_size,
            .rank = cfg.selector_rank,
        };
        cb.validate() catch return error.ShapeMismatch;

        return .{
            .gpa = gpa,
            .config = cfg,
            .format = .safetensors,
            .st_loader = st,
            .codebooks = cb,
        };
    }

    fn openGguf(gpa: Allocator, io: std.Io, path: []const u8) Error!HostCheckpoint {
        var diag: weights.gguf.Diagnostic = .{};
        var hdr = weights.gguf.parseFile(gpa, io, std.Io.Dir.cwd(), path, &diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.FileNotFound, error.AccessDenied => return error.OpenFailed,
            else => return error.InvalidCheckpoint,
        };
        errdefer hdr.deinit();

        const cfg = try DFlashConfig.fromGgufHeader(&hdr);

        const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);

        const mapped = std.posix.mmap(
            null,
            @intCast(hdr.file_size),
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            file.handle,
            0,
        ) catch return error.MmapFailed;
        errdefer std.posix.munmap(mapped);

        const pred_bytes = try ggufTensorSlice(&hdr, mapped, "selector_predecessor.weight", .bf16);
        const succ_bytes = try ggufTensorSlice(&hdr, mapped, "selector_successor.weight", .bf16);

        const cb: CodebookView = .{
            .predecessor_bf16 = pred_bytes,
            .successor_bf16 = succ_bytes,
            .vocab_size = cfg.vocab_size,
            .rank = cfg.selector_rank,
        };
        cb.validate() catch return error.ShapeMismatch;

        return .{
            .gpa = gpa,
            .config = cfg,
            .format = .gguf,
            .gguf_header = hdr,
            .gguf_mmap = mapped,
            .codebooks = cb,
        };
    }

    /// Unmaps every backing file and releases all host metadata.
    pub fn deinit(self: *HostCheckpoint) void {
        if (self.st_loader) |*st| st.deinit();
        if (self.gguf_mmap) |mapped| {
            if (comptime builtin.os.tag == .linux) {
                std.posix.madvise(@constCast(mapped.ptr), mapped.len, std.posix.MADV.DONTNEED) catch |err| {
                    log.debug("dflash gguf madvise DONTNEED failed: {t}", .{err});
                };
            }
            std.posix.munmap(mapped);
        }
        if (self.gguf_header) |*hdr| hdr.deinit();
        self.* = undefined;
    }

    /// Verifies that every tensor required by `self.config` is present with matching
    /// shape and supported dtype in the open checkpoint (host-only, zero GPU work).
    pub fn validateTensors(self: *const HostCheckpoint) Error!void {
        const c = &self.config;
        const h: u64 = c.hidden_size;
        const inter: u64 = c.intermediate_size;
        const q_dim: u64 = c.qDim();
        const kv_dim: u64 = c.kvDim();
        const fc_in: u64 = c.fcInDim();
        const hd: u64 = c.head_dim;
        const rank: u64 = c.selector_rank;

        try self.check2D("fc.weight", "fc.weight", h, fc_in);
        try self.check1D("hidden_norm.weight", "enc.output_norm.weight", h);
        try self.check1D("norm.weight", "output_norm.weight", h);
        try self.check2D("candidate_selector.hidden_projection.weight", "selector_hidden.weight", rank, h);

        var name_st: [96]u8 = undefined;
        var name_gg: [96]u8 = undefined;

        for (0..c.num_hidden_layers) |l| {
            try self.check1D(
                fmtName(&name_st, "layers.{d}.input_layernorm.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.attn_norm.weight", .{l}),
                h,
            );
            try self.check1D(
                fmtName(&name_st, "layers.{d}.post_attention_layernorm.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.ffn_norm.weight", .{l}),
                h,
            );
            try self.check1D(
                fmtName(&name_st, "layers.{d}.self_attn.q_norm.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.attn_q_norm.weight", .{l}),
                hd,
            );
            try self.check1D(
                fmtName(&name_st, "layers.{d}.self_attn.k_norm.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.attn_k_norm.weight", .{l}),
                hd,
            );
            try self.check2D(
                fmtName(&name_st, "layers.{d}.self_attn.q_proj.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.attn_q.weight", .{l}),
                q_dim,
                h,
            );
            try self.check2D(
                fmtName(&name_st, "layers.{d}.self_attn.k_proj.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.attn_k.weight", .{l}),
                kv_dim,
                h,
            );
            try self.check2D(
                fmtName(&name_st, "layers.{d}.self_attn.v_proj.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.attn_v.weight", .{l}),
                kv_dim,
                h,
            );
            try self.check2D(
                fmtName(&name_st, "layers.{d}.self_attn.o_proj.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.attn_output.weight", .{l}),
                h,
                q_dim,
            );
            try self.check2D(
                fmtName(&name_st, "layers.{d}.mlp.gate_proj.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.ffn_gate.weight", .{l}),
                inter,
                h,
            );
            try self.check2D(
                fmtName(&name_st, "layers.{d}.mlp.up_proj.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.ffn_up.weight", .{l}),
                inter,
                h,
            );
            try self.check2D(
                fmtName(&name_st, "layers.{d}.mlp.down_proj.weight", .{l}),
                fmtName(&name_gg, "blk.{d}.ffn_down.weight", .{l}),
                h,
                inter,
            );

            if (c.conv_kernel_size > 0) {
                const conv_out: u64 = c.convProjOutDim();
                const conv_base_elems: u64 = 2 * @as(u64, c.conv_kernel_size) * h;
                try self.checkFlatCount(
                    fmtName(&name_st, "layers.{d}.attention_conv.base_kernel", .{l}),
                    fmtName(&name_gg, "blk.{d}.attn_conv_base", .{l}),
                    conv_base_elems,
                );
                try self.check2D(
                    fmtName(&name_st, "layers.{d}.attention_conv.kernel_projection.weight", .{l}),
                    fmtName(&name_gg, "blk.{d}.attn_conv_proj.weight", .{l}),
                    conv_out,
                    h,
                );
                try self.checkFlatCount(
                    fmtName(&name_st, "layers.{d}.mlp_conv.base_kernel", .{l}),
                    fmtName(&name_gg, "blk.{d}.ffn_conv_base", .{l}),
                    conv_base_elems,
                );
                try self.check2D(
                    fmtName(&name_st, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}),
                    fmtName(&name_gg, "blk.{d}.ffn_conv_proj.weight", .{l}),
                    conv_out,
                    h,
                );
            }
        }
    }

    /// Resolves effective `(main_fmt, aux_fmt)` given a requested weight format.
    /// GGUF `Q4_K` checkpoints keep native `Q4_K` for main matrices and quantize
    /// auxiliary BF16 projections (`conv_proj`, `selector_hidden`) to `Q8_0` or `Q4_0`.
    pub fn resolveFormats(self: *const HostCheckpoint, requested: WeightFormat) struct { main: WeightFormat, aux: WeightFormat } {
        return switch (self.format) {
            .gguf => .{
                .main = .q4_k,
                .aux = if (requested == .q4_0) .q4_0 else .q8_0,
            },
            .safetensors => .{
                .main = if (requested == .q4_0) .q4_0 else .q8_0,
                .aux = if (requested == .q4_0) .q4_0 else .q8_0,
            },
        };
    }

    /// Computes the exact GPU arena size in bytes (including 256-byte tensor alignment)
    /// prior to issuing any CUDA allocation.
    pub fn estimateGpuBytes(self: *const HostCheckpoint, requested: WeightFormat) u64 {
        const fmts = self.resolveFormats(requested);
        return computeArenaLayout(&self.config, fmts.main, fmts.aux).total_bytes;
    }

    fn check1D(self: *const HostCheckpoint, st_name: []const u8, gg_name: []const u8, len: u64) Error!void {
        switch (self.format) {
            .safetensors => {
                const st = &(self.st_loader orelse return error.InvalidCheckpoint);
                const info = st.getTensorInfo(st_name) catch return error.TensorNotFound;
                if (info.ndim != 1 or info.shape[0] != len) return error.ShapeMismatch;
            },
            .gguf => {
                const hdr = &(self.gguf_header orelse return error.InvalidCheckpoint);
                const t = hdr.findTensor(gg_name) orelse return error.TensorNotFound;
                if (t.shape.len != 1 or t.shape[0] != len) return error.ShapeMismatch;
            },
        }
    }

    fn check2D(self: *const HostCheckpoint, st_name: []const u8, gg_name: []const u8, out_rows: u64, in_cols: u64) Error!void {
        switch (self.format) {
            .safetensors => {
                const st = &(self.st_loader orelse return error.InvalidCheckpoint);
                const info = st.getTensorInfo(st_name) catch return error.TensorNotFound;
                if (info.ndim != 2 or info.shape[0] != out_rows or info.shape[1] != in_cols) {
                    return error.ShapeMismatch;
                }
            },
            .gguf => {
                const hdr = &(self.gguf_header orelse return error.InvalidCheckpoint);
                const t = hdr.findTensor(gg_name) orelse return error.TensorNotFound;
                // GGUF stores inner-most dim first: `[in_cols, out_rows]`.
                if (t.shape.len != 2 or t.shape[0] != in_cols or t.shape[1] != out_rows) {
                    return error.ShapeMismatch;
                }
            },
        }
    }

    fn checkFlatCount(self: *const HostCheckpoint, st_name: []const u8, gg_name: []const u8, numel: u64) Error!void {
        switch (self.format) {
            .safetensors => {
                const st = &(self.st_loader orelse return error.InvalidCheckpoint);
                const info = st.getTensorInfo(st_name) catch return error.TensorNotFound;
                if (info.numel() != numel) return error.ShapeMismatch;
            },
            .gguf => {
                const hdr = &(self.gguf_header orelse return error.InvalidCheckpoint);
                const t = hdr.findTensor(gg_name) orelse return error.TensorNotFound;
                var prod: u64 = 1;
                for (t.shape) |d| prod *= d;
                if (prod != numel) return error.ShapeMismatch;
            },
        }
    }
};

/// Device pointers for one DFlash-2 Transformer decoder layer inside `GpuWeights.arena_ptr`.
pub const GpuLayerWeights = struct {
    /// Pre-attention RMSNorm weight (`[H] f32`).
    input_layernorm: DevicePtr,
    /// Post-attention RMSNorm weight (`[H] f32`).
    post_attention_layernorm: DevicePtr,
    /// Per-head Q RMSNorm weight (`[head_dim] f32`).
    q_norm: DevicePtr,
    /// Per-head K RMSNorm weight (`[head_dim] f32`).
    k_norm: DevicePtr,
    /// Query projection (`[q_dim, H]` in `main_fmt`).
    q_proj: DevicePtr,
    /// Key projection (`[kv_dim, H]` in `main_fmt`).
    k_proj: DevicePtr,
    /// Value projection (`[kv_dim, H]` in `main_fmt`).
    v_proj: DevicePtr,
    /// Output projection (`[H, q_dim]` in `main_fmt`).
    o_proj: DevicePtr,
    /// MLP gate projection (`[inter, H]` in `main_fmt`).
    gate_proj: DevicePtr,
    /// MLP up projection (`[inter, H]` in `main_fmt`).
    up_proj: DevicePtr,
    /// MLP down projection (`[H, inter]` in `main_fmt`).
    down_proj: DevicePtr,
    /// Pre/post-attention grouped conv static base kernel (`[2, K, H] f32`, `0` if disabled).
    attn_conv_base: DevicePtr,
    /// Pre/post-attention grouped conv dynamic projection (`[2*K*G, H]` in `aux_fmt`, `0` if disabled).
    attn_conv_proj: DevicePtr,
    /// Pre/post-MLP grouped conv static base kernel (`[2, K, H] f32`, `0` if disabled).
    mlp_conv_base: DevicePtr,
    /// Pre/post-MLP grouped conv dynamic projection (`[2*K*G, H]` in `aux_fmt`, `0` if disabled).
    mlp_conv_proj: DevicePtr,
};

/// Contiguous single-slab GPU weights allocation for a `DFlash2DraftModel`.
pub const GpuWeights = struct {
    /// Backing contiguous GPU allocation (256-byte aligned sub-tensors).
    arena_ptr: DevicePtr,
    /// Total allocated VRAM in bytes.
    arena_bytes: u64,
    /// Format of `fc`, `q/k/v/o_proj`, and `gate/up/down_proj`.
    main_fmt: WeightFormat,
    /// Format of `attn_conv_proj`, `mlp_conv_proj`, and `selector_hidden`.
    aux_fmt: WeightFormat,
    /// Target-tap fusion projection (`[H, num_taps * target_H]` in `main_fmt`).
    fc: DevicePtr,
    /// Context feature RMSNorm (`[H] f32`).
    hidden_norm: DevicePtr,
    /// Final backbone RMSNorm (`[H] f32`).
    norm: DevicePtr,
    /// Selector hidden projection (`[selector_rank, H]` in `aux_fmt`).
    selector_hidden: DevicePtr,
    /// Per-layer device weight descriptors (`len == num_hidden_layers`).
    layers: []GpuLayerWeights,

    /// Streams and quantizes all weights from `ckpt` into one VRAM-guarded GPU slab.
    pub fn uploadFromCheckpoint(
        gpa: Allocator,
        io: std.Io,
        ckpt: *const HostCheckpoint,
        requested_fmt: WeightFormat,
        vram_ceiling_bytes: u64,
        num_threads: usize,
    ) Error!GpuWeights {
        try ckpt.validateTensors();
        const fmts = ckpt.resolveFormats(requested_fmt);
        const c = &ckpt.config;
        const layout = computeArenaLayout(c, fmts.main, fmts.aux);

        // Hard card-wide VRAM safety guard BEFORE issuing cuMemAlloc.
        cuda.transfer.checkVramCeiling(vram_ceiling_bytes, layout.total_bytes) catch |err| switch (err) {
            error.VramLimitExceeded => return error.VramLimitExceeded,
            else => return err,
        };

        const arena_ptr = try cuda.memory.alloc(@intCast(layout.total_bytes));
        errdefer cuda.memory.free(arena_ptr) catch |err| log.warn("dflash arena free failed: {t}", .{err});

        const layers = try gpa.alloc(GpuLayerWeights, c.num_hidden_layers);
        errdefer gpa.free(layers);

        const pool = try QuantPool.init(gpa, io, num_threads);
        defer pool.deinit();

        const stage = try gpa.alloc(u8, layout.max_tensor_bytes);
        defer gpa.free(stage);

        var cur: u64 = 0;
        const fc_ptr = try uploadLinear(ckpt, pool, stage, arena_ptr, &cur, "fc.weight", "fc.weight", c.hidden_size, c.fcInDim(), fmts.main);
        const hidden_norm_ptr = try uploadF32(ckpt, stage, arena_ptr, &cur, "hidden_norm.weight", "enc.output_norm.weight", c.hidden_size);
        const norm_ptr = try uploadF32(ckpt, stage, arena_ptr, &cur, "norm.weight", "output_norm.weight", c.hidden_size);
        const sel_hidden_ptr = try uploadLinear(
            ckpt,
            pool,
            stage,
            arena_ptr,
            &cur,
            "candidate_selector.hidden_projection.weight",
            "selector_hidden.weight",
            c.selector_rank,
            c.hidden_size,
            fmts.aux,
        );

        var st_buf: [96]u8 = undefined;
        var gg_buf: [96]u8 = undefined;
        const has_conv = c.conv_kernel_size > 0;
        const conv_base_elems: usize = 2 * @as(usize, c.conv_kernel_size) * c.hidden_size;

        for (0..c.num_hidden_layers) |l| {
            layers[l] = .{
                .input_layernorm = try uploadF32(
                    ckpt,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.input_layernorm.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.attn_norm.weight", .{l}),
                    c.hidden_size,
                ),
                .post_attention_layernorm = try uploadF32(
                    ckpt,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.post_attention_layernorm.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.ffn_norm.weight", .{l}),
                    c.hidden_size,
                ),
                .q_norm = try uploadF32(
                    ckpt,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.self_attn.q_norm.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.attn_q_norm.weight", .{l}),
                    c.head_dim,
                ),
                .k_norm = try uploadF32(
                    ckpt,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.self_attn.k_norm.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.attn_k_norm.weight", .{l}),
                    c.head_dim,
                ),
                .q_proj = try uploadLinear(
                    ckpt,
                    pool,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.self_attn.q_proj.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.attn_q.weight", .{l}),
                    c.qDim(),
                    c.hidden_size,
                    fmts.main,
                ),
                .k_proj = try uploadLinear(
                    ckpt,
                    pool,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.self_attn.k_proj.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.attn_k.weight", .{l}),
                    c.kvDim(),
                    c.hidden_size,
                    fmts.main,
                ),
                .v_proj = try uploadLinear(
                    ckpt,
                    pool,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.self_attn.v_proj.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.attn_v.weight", .{l}),
                    c.kvDim(),
                    c.hidden_size,
                    fmts.main,
                ),
                .o_proj = try uploadLinear(
                    ckpt,
                    pool,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.self_attn.o_proj.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.attn_output.weight", .{l}),
                    c.hidden_size,
                    c.qDim(),
                    fmts.main,
                ),
                .gate_proj = try uploadLinear(
                    ckpt,
                    pool,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.mlp.gate_proj.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.ffn_gate.weight", .{l}),
                    c.intermediate_size,
                    c.hidden_size,
                    fmts.main,
                ),
                .up_proj = try uploadLinear(
                    ckpt,
                    pool,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.mlp.up_proj.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.ffn_up.weight", .{l}),
                    c.intermediate_size,
                    c.hidden_size,
                    fmts.main,
                ),
                .down_proj = try uploadLinear(
                    ckpt,
                    pool,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.mlp.down_proj.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.ffn_down.weight", .{l}),
                    c.hidden_size,
                    c.intermediate_size,
                    fmts.main,
                ),
                .attn_conv_base = if (has_conv) try uploadF32(
                    ckpt,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.attention_conv.base_kernel", .{l}),
                    fmtName(&gg_buf, "blk.{d}.attn_conv_base", .{l}),
                    conv_base_elems,
                ) else 0,
                .attn_conv_proj = if (has_conv) try uploadLinear(
                    ckpt,
                    pool,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.attn_conv_proj.weight", .{l}),
                    c.convProjOutDim(),
                    c.hidden_size,
                    fmts.aux,
                ) else 0,
                .mlp_conv_base = if (has_conv) try uploadF32(
                    ckpt,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.mlp_conv.base_kernel", .{l}),
                    fmtName(&gg_buf, "blk.{d}.ffn_conv_base", .{l}),
                    conv_base_elems,
                ) else 0,
                .mlp_conv_proj = if (has_conv) try uploadLinear(
                    ckpt,
                    pool,
                    stage,
                    arena_ptr,
                    &cur,
                    fmtName(&st_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}),
                    fmtName(&gg_buf, "blk.{d}.ffn_conv_proj.weight", .{l}),
                    c.convProjOutDim(),
                    c.hidden_size,
                    fmts.aux,
                ) else 0,
            };
        }

        return .{
            .arena_ptr = arena_ptr,
            .arena_bytes = layout.total_bytes,
            .main_fmt = fmts.main,
            .aux_fmt = fmts.aux,
            .fc = fc_ptr,
            .hidden_norm = hidden_norm_ptr,
            .norm = norm_ptr,
            .selector_hidden = sel_hidden_ptr,
            .layers = layers,
        };
    }

    /// Frees the GPU weight slab and host layer table.
    pub fn deinit(self: *GpuWeights, gpa: Allocator) void {
        if (self.arena_ptr != 0) {
            cuda.memory.free(self.arena_ptr) catch |err| log.warn("dflash weights free failed: {t}", .{err});
        }
        if (self.layers.len > 0) gpa.free(self.layers);
        self.* = undefined;
    }
};

const ArenaLayout = struct {
    total_bytes: u64,
    max_tensor_bytes: usize,
};

fn alignUp256(x: u64) u64 {
    return (x + 255) & ~@as(u64, 255);
}

fn addSpan(total: *u64, max_bytes: *usize, n_bytes: usize) void {
    total.* = alignUp256(total.*) + n_bytes;
    if (n_bytes > max_bytes.*) max_bytes.* = n_bytes;
}

fn computeArenaLayout(c: *const DFlashConfig, main_fmt: WeightFormat, aux_fmt: WeightFormat) ArenaLayout {
    var total: u64 = 0;
    var max_bytes: usize = 0;

    addSpan(&total, &max_bytes, main_fmt.matrixBytes(c.hidden_size, c.fcInDim()));
    addSpan(&total, &max_bytes, @as(usize, c.hidden_size) * 4); // hidden_norm
    addSpan(&total, &max_bytes, @as(usize, c.hidden_size) * 4); // norm
    addSpan(&total, &max_bytes, aux_fmt.matrixBytes(c.selector_rank, c.hidden_size));

    const has_conv = c.conv_kernel_size > 0;
    const conv_base_bytes: usize = 2 * @as(usize, c.conv_kernel_size) * @as(usize, c.hidden_size) * 4;
    const conv_proj_bytes: usize = if (has_conv) aux_fmt.matrixBytes(c.convProjOutDim(), c.hidden_size) else 0;

    for (0..c.num_hidden_layers) |_| {
        addSpan(&total, &max_bytes, @as(usize, c.hidden_size) * 4); // input_layernorm
        addSpan(&total, &max_bytes, @as(usize, c.hidden_size) * 4); // post_attention_layernorm
        addSpan(&total, &max_bytes, @as(usize, c.head_dim) * 4); // q_norm
        addSpan(&total, &max_bytes, @as(usize, c.head_dim) * 4); // k_norm
        addSpan(&total, &max_bytes, main_fmt.matrixBytes(c.qDim(), c.hidden_size));
        addSpan(&total, &max_bytes, main_fmt.matrixBytes(c.kvDim(), c.hidden_size));
        addSpan(&total, &max_bytes, main_fmt.matrixBytes(c.kvDim(), c.hidden_size));
        addSpan(&total, &max_bytes, main_fmt.matrixBytes(c.hidden_size, c.qDim()));
        addSpan(&total, &max_bytes, main_fmt.matrixBytes(c.intermediate_size, c.hidden_size));
        addSpan(&total, &max_bytes, main_fmt.matrixBytes(c.intermediate_size, c.hidden_size));
        addSpan(&total, &max_bytes, main_fmt.matrixBytes(c.hidden_size, c.intermediate_size));
        if (has_conv) {
            addSpan(&total, &max_bytes, conv_base_bytes);
            addSpan(&total, &max_bytes, conv_proj_bytes);
            addSpan(&total, &max_bytes, conv_base_bytes);
            addSpan(&total, &max_bytes, conv_proj_bytes);
        }
    }

    return .{ .total_bytes = alignUp256(total), .max_tensor_bytes = max_bytes };
}

fn uploadF32(
    ckpt: *const HostCheckpoint,
    stage: []u8,
    arena_ptr: DevicePtr,
    cur: *u64,
    st_name: []const u8,
    gg_name: []const u8,
    numel: usize,
) Error!DevicePtr {
    const n_bytes = numel * 4;
    const dst_slice = stage[0..n_bytes];
    const dst_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, dst_slice));

    switch (ckpt.format) {
        .safetensors => {
            const st = &(ckpt.st_loader orelse return error.InvalidCheckpoint);
            try st.copyTensorToF32(st_name, dst_f32);
        },
        .gguf => {
            const hdr = &(ckpt.gguf_header orelse return error.InvalidCheckpoint);
            const mapped = ckpt.gguf_mmap orelse return error.InvalidCheckpoint;
            const t = hdr.findTensor(gg_name) orelse return error.TensorNotFound;
            const raw = try ggufTensorRaw(hdr, mapped, t);
            switch (t.format) {
                .f32 => {
                    if (raw.len != n_bytes) return error.ShapeMismatch;
                    @memcpy(dst_slice, raw);
                },
                .bf16 => {
                    if (raw.len != numel * 2) return error.ShapeMismatch;
                    weights.safetensors_loader.bf16BytesToF32(raw, dst_f32);
                },
                .f16 => {
                    if (raw.len != numel * 2) return error.ShapeMismatch;
                    try weights.safetensors_loader.convertBytesToF32(.f16, raw, dst_f32);
                },
                else => return error.UnsupportedDType,
            }
        },
    }

    const off = alignUp256(cur.*);
    const dev = arena_ptr + off;
    try cuda.memory.copyHtoD(dev, dst_slice);
    cur.* = off + n_bytes;
    return dev;
}

fn uploadLinear(
    ckpt: *const HostCheckpoint,
    pool: *QuantPool,
    stage: []u8,
    arena_ptr: DevicePtr,
    cur: *u64,
    st_name: []const u8,
    gg_name: []const u8,
    rows: usize,
    cols: usize,
    fmt: WeightFormat,
) Error!DevicePtr {
    const n_bytes = fmt.matrixBytes(rows, cols);
    const off = alignUp256(cur.*);
    const dev = arena_ptr + off;

    switch (ckpt.format) {
        .safetensors => {
            const st = &(ckpt.st_loader orelse return error.InvalidCheckpoint);
            const ts = try st.getTensor(st_name);
            const dst = stage[0..n_bytes];
            switch (ts.info.dtype) {
                .bf16 => switch (fmt) {
                    .q8_0 => pool.quantizeBf16ToQ80(ts.bytes, dst, rows, cols),
                    .q4_0 => pool.quantizeBf16ToQ40(ts.bytes, dst, rows, cols),
                    .q4_k => return error.UnsupportedDType,
                },
                .f16 => switch (fmt) {
                    .q8_0 => pool.quantizeF16ToQ80(ts.bytes, dst, rows, cols),
                    .q4_0 => weights.safetensors_loader.quantizeF16ToQ40Parallel(ts.bytes, dst, rows, cols, pool.n_workers),
                    .q4_k => return error.UnsupportedDType,
                },
                else => return error.UnsupportedDType,
            }
            try cuda.memory.copyHtoD(dev, dst);
        },
        .gguf => {
            const hdr = &(ckpt.gguf_header orelse return error.InvalidCheckpoint);
            const mapped = ckpt.gguf_mmap orelse return error.InvalidCheckpoint;
            const t = hdr.findTensor(gg_name) orelse return error.TensorNotFound;
            const raw = try ggufTensorRaw(hdr, mapped, t);
            switch (fmt) {
                .q4_k => {
                    if (t.format != .q4_k or raw.len != n_bytes) return error.UnsupportedDType;
                    try cuda.memory.copyHtoD(dev, raw);
                },
                .q8_0 => {
                    const dst = stage[0..n_bytes];
                    switch (t.format) {
                        .bf16 => pool.quantizeBf16ToQ80(raw, dst, rows, cols),
                        .f16 => pool.quantizeF16ToQ80(raw, dst, rows, cols),
                        else => return error.UnsupportedDType,
                    }
                    try cuda.memory.copyHtoD(dev, dst);
                },
                .q4_0 => {
                    const dst = stage[0..n_bytes];
                    switch (t.format) {
                        .bf16 => pool.quantizeBf16ToQ40(raw, dst, rows, cols),
                        .f16 => weights.safetensors_loader.quantizeF16ToQ40Parallel(raw, dst, rows, cols, pool.n_workers),
                        else => return error.UnsupportedDType,
                    }
                    try cuda.memory.copyHtoD(dev, dst);
                },
            }
        },
    }

    cur.* = off + n_bytes;
    return dev;
}

fn ggufTensorRaw(
    hdr: *const weights.gguf.Header,
    mapped: []const u8,
    t: anytype,
) Error![]const u8 {
    const start: usize = @intCast(hdr.data_offset + t.offset);
    const len: usize = @intCast(t.bytes);
    if (start > mapped.len or len > mapped.len - start) return error.InvalidCheckpoint;
    return mapped[start..][0..len];
}

fn ggufTensorSlice(
    hdr: *const weights.gguf.Header,
    mapped: []const u8,
    name: []const u8,
    expected_fmt: quant.Format,
) Error![]const u8 {
    const t = hdr.findTensor(name) orelse return error.TensorNotFound;
    if (t.format != expected_fmt) return error.UnsupportedDType;
    return ggufTensorRaw(hdr, mapped, t);
}

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.mem.print(buf, fmt, args) catch buf[0..0];
}

// ============================================================================
// Unit Tests (Host-Only, Zero CUDA)
// ============================================================================

test "HostCheckpoint opens and validates all three real on-disk DFlash-2 checkpoints" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Case = struct {
        path: []const u8,
        expected_fmt: CheckpointFormat,
        expected_hidden: u32,
        expected_block: u32,
        expected_taps: u32,
        expected_topk: u32,
    };
    const cases = [_]Case{
        .{
            .path = "/home/vsidot/.cache/huggingface/hub/models--TensorFold--NemoChonk-Nano-95B-A7B-DFlash2/snapshots/58774b4a72a121a0ed1dfdb33de1504649b11a3f",
            .expected_fmt = .safetensors,
            .expected_hidden = 3072,
            .expected_block = 16,
            .expected_taps = 4,
            .expected_topk = 32,
        },
        .{
            .path = "/home/vsidot/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/c5a9152602aa9af9165e518f1df3aa09688217fe",
            .expected_fmt = .safetensors,
            .expected_hidden = 2048,
            .expected_block = 8,
            .expected_taps = 2,
            .expected_topk = 16,
        },
        .{
            .path = "/home/vsidot/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-GGUF/snapshots/916bf4e6737f6e99751310a7d4c569f21da516aa/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            .expected_fmt = .gguf,
            .expected_hidden = 6656,
            .expected_block = 16,
            .expected_taps = 2,
            .expected_topk = 16,
        },
    };

    for (cases) |tc| {
        if (HostCheckpoint.open(gpa, io, tc.path)) |ckpt_val| {
            var ckpt = ckpt_val;
            defer ckpt.deinit();

            try std.testing.expectEqual(tc.expected_fmt, ckpt.format);
            try std.testing.expectEqual(tc.expected_hidden, ckpt.config.hidden_size);
            try std.testing.expectEqual(tc.expected_block, ckpt.config.block_size);
            try std.testing.expectEqual(tc.expected_taps, ckpt.config.conv_kernel_size);
            try std.testing.expectEqual(tc.expected_topk, ckpt.config.selector_top_k);
            try ckpt.validateTensors();

            // Verify zero-copy mmap codebooks are readable and non-empty.
            const row0 = try ckpt.codebooks.predecessorRow(0);
            try std.testing.expectEqual(@as(usize, ckpt.config.selector_rank) * 2, row0.len);

            // Verify VRAM estimate stays compact (< 2.5 GiB for every model!).
            const q8_bytes = ckpt.estimateGpuBytes(.q8_0);
            const q4_bytes = ckpt.estimateGpuBytes(.q4_0);
            try std.testing.expect(q8_bytes > 0 and q8_bytes < 2500 * 1024 * 1024);
            try std.testing.expect(q4_bytes > 0 and q4_bytes <= q8_bytes);
        } else |err| switch (err) {
            error.OpenFailed => {},
            else => return err,
        }
    }
}
