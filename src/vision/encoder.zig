//! Ephemeral GPU vision encoder for Qwen3-VL / Qwen4 (`mmproj-BF16.gguf`).
//!
//! Holds **0 bytes of VRAM at rest**: `open()` only parses the GGUF header
//! (~120 KiB) and loads the compiled NVPTX kernel module. On `encodeBatch()`,
//! it temporarily borrows VRAM (optionally shrinking `ElasticExpertPool` via
//! `VramGuard` so total card VRAM stays strictly `<= 22 GiB`), streams the
//! ~861 MiB BF16 weights into one contiguous temporary device buffer, runs the
//! 27-layer ViT + 2x2 spatial merger + MLP projector, copies the small
//! `[nx * ny, 2048]` F32 embeddings to host, and frees 100% of the vision VRAM
//! before returning.

const std = @import("std");
const log = std.log.scoped(.vision);
const cuda = @import("cuda");
const weights = @import("weights");
const image = @import("image.zig");
const ofa = @import("ofa.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const gguf = weights.gguf;

/// Hard card-wide VRAM ceiling (22 GiB) matching `AGENTS.md` machine safety.
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;

/// YUV -> RGB color matrix selector matching `visionNv12ResizeNormalizeQwen3Vl`.
pub const ColorMatrix = enum(u32) {
    /// Rec.709 limited range (`Y` in `[16, 235]`, `UV` in `[16, 240]`, default HD/NVDEC).
    bt709_limited = 0,
    /// Rec.601 limited range (`Y` in `[16, 235]`, `UV` in `[16, 240]`).
    bt601_limited = 1,
    /// Rec.709 full range (`[0, 255]`).
    bt709_full = 2,
    /// Rec.601 full range (`[0, 255]`).
    bt601_full = 3,
};

/// Unified host-level VRAM lease hook (`cuda.transfer.ResourceHook`).
pub const VramBorrowHook = cuda.transfer.ResourceHook;

/// Encoded visual embeddings for one image, ready to inject into backbone prefill.
pub const EncodedImage = struct {
    /// Merged visual token grid width (`width / 32`).
    nx: u32,
    /// Merged visual token grid height (`height / 32`).
    ny: u32,
    /// Projection width (`2048` for Qwen4-35B-A3B).
    d_proj: u32,
    /// Row-major F32 embeddings `[nx * ny, d_proj]`.
    embd: []f32,

    /// Number of visual tokens (`nx * ny`).
    pub fn nTokens(self: EncodedImage) u32 {
        return self.nx * self.ny;
    }

    /// M-RoPE position advance (`max(nx, ny)` for Qwen3-VL / Qwen4).
    pub fn nRopePos(self: EncodedImage) u32 {
        return @max(self.nx, self.ny);
    }

    /// M-RoPE delta contributed by this image (`nx * ny - max(nx, ny)`).
    pub fn ropeDelta(self: EncodedImage) u32 {
        return self.nTokens() - self.nRopePos();
    }

    /// Release owned embeddings.
    pub fn deinit(self: *EncodedImage, gpa: Allocator) void {
        gpa.free(self.embd);
        self.* = undefined;
    }
};

/// Errors returned by `VisionEncoder`.
pub const Error = error{
    OutOfMemory,
    UnsupportedMmproj,
    MissingTensor,
    InvalidTensorShape,
    VramLimitExceeded,
    ReadFailed,
} || cuda.Error || gguf.ParseFileError || image.Error;

/// Weight and activation quantization mode for ViT and MLP projector GEMMs.
pub const QuantMode = enum {
    /// Per-row symmetric INT8 weights and dynamic activations rotated with
    /// orthogonal block-128 Randomized Hadamard Transform (`RHT128`, QuaRot /
    /// ConvRot), computed on `sm_86` INT8 IMMA (`m16n8k32`, 142 TOPS).
    /// Halves `mmproj` VRAM (`~861 -> ~445 MiB`) while spreading ViT outliers.
    int8_rht,
    /// Plain per-row symmetric INT8 without Hadamard rotation (for A/B ablation).
    int8,
    /// Reference unquantized BF16 weights with TF32 (`m16n8k8`) Tensor Cores.
    bf16,
};

/// Block size for the orthogonal Randomized Hadamard Transform (`RHT128`).
pub const rht_block: u32 = 128;

/// Deterministic Rademacher sign diagonal matching `rht128_signs` in `kernels.zig`.
pub const rht128_signs: [rht_block]f32 = blk: {
    var out: [rht_block]f32 = undefined;
    var state: u32 = 0x5649_534E; // "VISN"
    for (&out) |*dst| {
        state = state *% 1664525 +% 1013904223;
        dst.* = if ((state >> 31) == 0) 1.0 else -1.0;
    }
    break :blk out;
};

/// Forward CPU `RHT128` (`(1 / sqrt(128)) * FWHT_128(D * v)`) in place.
/// Exact orthogonal companion to `rht128Warp` in `src/vision/kernels.zig`.
pub fn rht128Cpu(v: *[rht_block]f32) void {
    for (0..rht_block) |i| v[i] *= rht128_signs[i];
    var step: usize = 1;
    while (step < rht_block) : (step *= 2) {
        var base: usize = 0;
        while (base < rht_block) : (base += step * 2) {
            for (0..step) |j| {
                const a = v[base + j];
                const b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
    const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, rht_block));
    for (0..rht_block) |i| v[i] *= inv_sqrt;
}

const LayerOffsets = struct {
    ln1_w: u64,
    ln1_b: u64,
    qkv_w: u64,
    qkv_s: u64 = 0,
    qkv_b: u64,
    o_w: u64,
    o_s: u64 = 0,
    o_b: u64,
    ln2_w: u64,
    ln2_b: u64,
    ffn_up_w: u64,
    ffn_up_s: u64 = 0,
    ffn_up_b: u64,
    ffn_down_w: u64,
    ffn_down_s: u64 = 0,
    ffn_down_b: u64,
};

const TensorOffsets = struct {
    patch_w0: u64,
    patch_w1: u64,
    patch_b: u64,
    pos_embd: u64,
    post_ln_w: u64,
    post_ln_b: u64,
    mm0_w: u64,
    mm0_s: u64 = 0,
    mm0_b: u64,
    mm2_w: u64,
    mm2_s: u64 = 0,
    mm2_b: u64,
    layers: []LayerOffsets,
};

const CopySpan = struct {
    src_off: u64,
    dst_off: u64,
    bytes: u64,
};

const SrcFormat = enum { bf16, f16, f32 };

const QuantMatrixSpec = struct {
    src_off: u64,
    src_bytes: u64,
    src_fmt: SrcFormat,
    dst_q_off: u64,
    dst_s_off: u64,
    m_cols: u32,
    k_dim: u32,
    k_pad: u32,
};

/// Compiled vision kernel module + parsed `mmproj` metadata.
pub const VisionEncoder = struct {
    path: []u8,
    data_offset: u64,
    weights_bytes: u64,
    quant_mode: QuantMode,

    // Architecture hyperparameters from GGUF metadata.
    n_layer: u32,
    d_embd: u32,
    d_ff: u32,
    n_head: u32,
    d_head: u32,
    d_proj: u32,
    patch_size: u32,
    merge_size: u32,
    pos_grid: u32,
    eps: f32,
    preproc_opts: image.PreprocessOpts,

    offsets: TensorOffsets,
    /// Packing plan for `.int8_rht` / `.int8` (empty for `.bf16`).
    copy_spans: []CopySpan,
    quant_mats: []QuantMatrixSpec,

    // CUDA module & kernel functions (zero weight VRAM held).
    module: cuda.Module,
    fn_patch_embed: cuda.Function,
    fn_layernorm: cuda.Function,
    fn_gemm_bf16: cuda.Function,
    fn_quant_act_rht: cuda.Function,
    fn_gemm_int8: cuda.Function,
    fn_rope_2d: cuda.Function,
    fn_flash_attn: cuda.Function,
    fn_nv12_resize_norm: cuda.Function,
    fn_rgb_resize_norm: cuda.Function,

    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,
    /// Optional lazily-populated pinned host mirror of `mmproj` weights (0 MiB VRAM at rest,
    /// 0 MiB host RAM until the first vision request; streams at full PCIe DMA bandwidth).
    pinned_weights: ?cuda.memory.HostBuffer = null,
    /// Pageable fallback cache if pinned `cuMemHostAlloc` is unavailable.
    host_weights_fallback: ?[]u8 = null,

    /// Parse `mmproj_path` header and load the compiled vision GPU kernels using
    /// the default `.int8_rht` (INT8 + RHT128 Hadamard rotation + IMMA.16832) mode.
    /// Allocates **0 bytes** of weight VRAM until `encodeBatch` is called.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        mmproj_path: []const u8,
        kernel_image: [:0]const u8,
    ) Error!VisionEncoder {
        return openWithMode(gpa, io, mmproj_path, kernel_image, .int8_rht);
    }

    /// Parse `mmproj_path` header and load the compiled vision GPU kernels with
    /// an explicit `QuantMode` (`.int8_rht`, `.int8`, or `.bf16`).
    /// Allocates **0 bytes** of weight VRAM until `encodeBatch` is called.
    pub fn openWithMode(
        gpa: Allocator,
        io: std.Io,
        mmproj_path: []const u8,
        kernel_image: [:0]const u8,
        quant_mode: QuantMode,
    ) Error!VisionEncoder {
        var diag: gguf.Diagnostic = .{};
        var header = try gguf.parseFile(gpa, io, std.Io.Dir.cwd(), mmproj_path, &diag);
        defer header.deinit();

        // Validate projector type (`qwen3vl_merger`).
        const proj_type = header.getString("clip.projector_type") catch return error.UnsupportedMmproj;
        if (!std.mem.eql(u8, proj_type, "qwen3vl_merger")) return error.UnsupportedMmproj;

        const n_layer = header.getInt(u32, "clip.vision.block_count") catch return error.UnsupportedMmproj;
        const d_embd = header.getInt(u32, "clip.vision.embedding_length") catch return error.UnsupportedMmproj;
        const d_ff = header.getInt(u32, "clip.vision.feed_forward_length") catch return error.UnsupportedMmproj;
        const n_head = header.getInt(u32, "clip.vision.attention.head_count") catch return error.UnsupportedMmproj;
        const d_proj = header.getInt(u32, "clip.vision.projection_dim") catch return error.UnsupportedMmproj;
        const patch_size = header.getInt(u32, "clip.vision.patch_size") catch 16;
        const merge_size = header.getInt(u32, "clip.vision.spatial_merge_size") catch 2;
        const eps: f32 = @floatCast(header.getFloat("clip.vision.attention.layer_norm_epsilon") catch 1e-6);

        if (n_head == 0 or d_embd % n_head != 0) return error.UnsupportedMmproj;
        const d_head = d_embd / n_head;
        if (d_head != 72 or patch_size != 16 or merge_size != 2) return error.UnsupportedMmproj;

        // Read optional image mean/std.
        var preproc_opts: image.PreprocessOpts = .{
            .patch_size = patch_size,
            .merge_size = merge_size,
        };
        if (header.metadata.get("clip.vision.image_mean")) |val| {
            if (val == .array and val.array == .float32 and val.array.float32.len == 3) {
                preproc_opts.mean = val.array.float32[0..3].*;
            }
        }
        if (header.metadata.get("clip.vision.image_std")) |val| {
            if (val == .array and val.array == .float32 and val.array.float32.len == 3) {
                preproc_opts.std_dev = val.array.float32[0..3].*;
            }
        }

        // Index tensors by name.
        var by_name: std.StringHashMapUnmanaged(usize) = .empty;
        defer by_name.deinit(gpa);
        try by_name.ensureTotalCapacity(gpa, @intCast(header.tensors.len));
        for (header.tensors, 0..) |t, i| {
            by_name.putAssumeCapacity(t.name, i);
        }

        const pos_idx = by_name.get("v.position_embd.weight") orelse return error.MissingTensor;
        const pos_n = header.tensors[pos_idx].shape[1];
        const pos_grid: u32 = @intFromFloat(@sqrt(@as(f64, @floatFromInt(pos_n))));
        if (@as(u64, pos_grid) * pos_grid != pos_n) return error.InvalidTensorShape;

        const d_merge: u32 = d_embd * 4;
        const effective_mode: QuantMode = quant_mode;

        const layers = try gpa.alloc(LayerOffsets, n_layer);
        errdefer gpa.free(layers);

        var copy_list: std.ArrayList(CopySpan) = .empty;
        errdefer copy_list.deinit(gpa);
        var quant_list: std.ArrayList(QuantMatrixSpec) = .empty;
        errdefer quant_list.deinit(gpa);

        const Builder = struct {
            hdr: *const gguf.Header,
            map: *const std.StringHashMapUnmanaged(usize),
            gpa: Allocator,
            mode: QuantMode,
            cur: u64 = 0,
            copies: *std.ArrayList(CopySpan),
            quants: *std.ArrayList(QuantMatrixSpec),

            fn copyTensor(b: *@This(), name: []const u8) Error!u64 {
                const idx = b.map.get(name) orelse return error.MissingTensor;
                const t = b.hdr.tensors[idx];
                if (b.mode == .bf16) return t.offset;
                const dst = alignUp(b.cur, 256);
                try b.copies.append(b.gpa, .{
                    .src_off = t.offset,
                    .dst_off = dst,
                    .bytes = t.bytes,
                });
                b.cur = alignUp(dst + t.bytes, 256);
                return dst;
            }

            fn copyLayerTensor(b: *@This(), il: usize, suffix: []const u8) Error!u64 {
                var name_buf: [64]u8 = undefined;
                const name = std.mem.print(&name_buf, "v.blk.{d}.{s}", .{ il, suffix }) catch return error.MissingTensor;
                return b.copyTensor(name);
            }

            const MatRef = struct { w: u64, s: u64 };

            fn quantMatrix(b: *@This(), name: []const u8, m_cols: u32, k_dim: u32) Error!MatRef {
                const idx = b.map.get(name) orelse return error.MissingTensor;
                const t = b.hdr.tensors[idx];
                if (b.mode == .bf16) return .{ .w = t.offset, .s = 0 };
                const src_fmt: SrcFormat = switch (t.format) {
                    .bf16 => .bf16,
                    .f16 => .f16,
                    .f32 => .f32,
                    else => return error.UnsupportedMmproj,
                };
                const k_pad: u32 = alignUp32(k_dim, rht_block);
                const n_blocks: u64 = k_pad / rht_block;
                const q_bytes: u64 = @as(u64, m_cols) * k_pad;
                const s_bytes: u64 = @as(u64, m_cols) * n_blocks * @sizeOf(f32);
                const dst_q = alignUp(b.cur, 256);
                const dst_s = alignUp(dst_q + q_bytes, 256);
                b.cur = alignUp(dst_s + s_bytes, 256);
                try b.quants.append(b.gpa, .{
                    .src_off = t.offset,
                    .src_bytes = t.bytes,
                    .src_fmt = src_fmt,
                    .dst_q_off = dst_q,
                    .dst_s_off = dst_s,
                    .m_cols = m_cols,
                    .k_dim = k_dim,
                    .k_pad = k_pad,
                });
                return .{ .w = dst_q, .s = dst_s };
            }

            fn quantLayerMatrix(b: *@This(), il: usize, suffix: []const u8, m_cols: u32, k_dim: u32) Error!MatRef {
                var name_buf: [64]u8 = undefined;
                const name = std.mem.print(&name_buf, "v.blk.{d}.{s}", .{ il, suffix }) catch return error.MissingTensor;
                return b.quantMatrix(name, m_cols, k_dim);
            }
        };

        var bld: Builder = .{
            .hdr = &header,
            .map = &by_name,
            .gpa = gpa,
            .mode = effective_mode,
            .copies = &copy_list,
            .quants = &quant_list,
        };

        const patch_w0 = try bld.copyTensor("v.patch_embd.weight");
        const patch_w1 = try bld.copyTensor("v.patch_embd.weight.1");
        const patch_b = try bld.copyTensor("v.patch_embd.bias");
        const pos_embd = try bld.copyTensor("v.position_embd.weight");
        const post_ln_w = try bld.copyTensor("v.post_ln.weight");
        const post_ln_b = try bld.copyTensor("v.post_ln.bias");
        const mm0 = try bld.quantMatrix("mm.0.weight", d_merge, d_merge);
        const mm0_b = try bld.copyTensor("mm.0.bias");
        const mm2 = try bld.quantMatrix("mm.2.weight", d_proj, d_merge);
        const mm2_b = try bld.copyTensor("mm.2.bias");

        for (0..n_layer) |il| {
            const qkv = try bld.quantLayerMatrix(il, "attn_qkv.weight", 3 * d_embd, d_embd);
            const o = try bld.quantLayerMatrix(il, "attn_out.weight", d_embd, d_embd);
            const ffn_up = try bld.quantLayerMatrix(il, "ffn_up.weight", d_ff, d_embd);
            const ffn_down = try bld.quantLayerMatrix(il, "ffn_down.weight", d_embd, d_ff);
            layers[il] = .{
                .ln1_w = try bld.copyLayerTensor(il, "ln1.weight"),
                .ln1_b = try bld.copyLayerTensor(il, "ln1.bias"),
                .qkv_w = qkv.w,
                .qkv_s = qkv.s,
                .qkv_b = try bld.copyLayerTensor(il, "attn_qkv.bias"),
                .o_w = o.w,
                .o_s = o.s,
                .o_b = try bld.copyLayerTensor(il, "attn_out.bias"),
                .ln2_w = try bld.copyLayerTensor(il, "ln2.weight"),
                .ln2_b = try bld.copyLayerTensor(il, "ln2.bias"),
                .ffn_up_w = ffn_up.w,
                .ffn_up_s = ffn_up.s,
                .ffn_up_b = try bld.copyLayerTensor(il, "ffn_up.bias"),
                .ffn_down_w = ffn_down.w,
                .ffn_down_s = ffn_down.s,
                .ffn_down_b = try bld.copyLayerTensor(il, "ffn_down.bias"),
            };
        }

        const offsets: TensorOffsets = .{
            .patch_w0 = patch_w0,
            .patch_w1 = patch_w1,
            .patch_b = patch_b,
            .pos_embd = pos_embd,
            .post_ln_w = post_ln_w,
            .post_ln_b = post_ln_b,
            .mm0_w = mm0.w,
            .mm0_s = mm0.s,
            .mm0_b = mm0_b,
            .mm2_w = mm2.w,
            .mm2_s = mm2.s,
            .mm2_b = mm2_b,
            .layers = layers,
        };

        const weights_bytes = if (effective_mode == .bf16)
            header.file_size - header.data_offset
        else
            bld.cur;
        const copy_spans = try copy_list.toOwnedSlice(gpa);
        errdefer gpa.free(copy_spans);
        const quant_mats = try quant_list.toOwnedSlice(gpa);
        errdefer gpa.free(quant_mats);

        const path_copy = try gpa.dupe(u8, mmproj_path);
        errdefer gpa.free(path_copy);

        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernel_image, &jit);
        errdefer module.unload() catch |err| log.warn("vision module unload failed on errdefer: {t}", .{err});

        return .{
            .path = path_copy,
            .data_offset = header.data_offset,
            .weights_bytes = weights_bytes,
            .quant_mode = effective_mode,
            .n_layer = n_layer,
            .d_embd = d_embd,
            .d_ff = d_ff,
            .n_head = n_head,
            .d_head = d_head,
            .d_proj = d_proj,
            .patch_size = patch_size,
            .merge_size = merge_size,
            .pos_grid = pos_grid,
            .eps = eps,
            .preproc_opts = preproc_opts,
            .offsets = offsets,
            .copy_spans = copy_spans,
            .quant_mats = quant_mats,
            .module = module,
            .fn_patch_embed = try module.function("visionPatchEmbed"),
            .fn_layernorm = try module.function("visionLayerNorm"),
            .fn_gemm_bf16 = try module.function("visionGemmBf16"),
            .fn_quant_act_rht = try module.function("visionQuantActRht"),
            .fn_gemm_int8 = try module.function("visionGemmInt8Imma"),
            .fn_rope_2d = try module.function("visionRope2d"),
            .fn_flash_attn = try module.function("visionFlashAttn"),
            .fn_nv12_resize_norm = try module.function("visionNv12ResizeNormalizeQwen3Vl"),
            .fn_rgb_resize_norm = try module.function("visionRgbResizeNormalizeQwen3Vl"),
        };
    }

    /// Release CPU metadata, pinned host mirror (if populated), and unload the CUDA kernel module.
    pub fn deinit(self: *VisionEncoder, gpa: Allocator) void {
        if (self.pinned_weights) |buf| cuda.memory.freeHost(buf) catch |err| log.warn("vision freeHost failed: {t}", .{err});
        if (self.host_weights_fallback) |buf| gpa.free(buf);
        self.module.unload() catch |err| log.warn("vision module unload failed: {t}", .{err});
        gpa.free(self.copy_spans);
        gpa.free(self.quant_mats);
        gpa.free(self.offsets.layers);
        gpa.free(self.path);
        self.* = undefined;
    }

    fn alignUp(v: u64, a: u64) u64 {
        return std.mem.alignForward(u64, v, a);
    }

    fn alignUp32(v: u32, a: u32) u32 {
        return std.mem.alignForward(u32, v, a);
    }

    const ScratchLayout = struct {
        off_chw: u64,
        off_x: u64,
        off_x_norm: u64,
        off_work_a: u64,
        off_work_b: u64,
        off_xq: u64,
        off_xs: u64,
        total_bytes: u64,
    };

    fn scratchLayout(self: *const VisionEncoder, max_n_patches: u32) ScratchLayout {
        const n_p: u64 = max_n_patches;
        const n_img: u64 = n_p / 4;
        const d: u64 = self.d_embd;
        const d_ff: u64 = self.d_ff;
        const d_merge: u64 = d * 4;
        const d_proj: u64 = self.d_proj;

        var cur: u64 = 0;
        const off_chw = cur;
        cur = alignUp(cur + n_p * 768 * @sizeOf(f32), 256);
        const off_x = cur;
        cur = alignUp(cur + n_p * d * @sizeOf(f32), 256);
        const off_x_norm = cur;
        cur = alignUp(cur + n_p * d * @sizeOf(f32), 256);
        const off_work_a = cur;
        const work_a_elems = @max(@max(n_p * 3 * d, n_p * d_ff), n_img * d_merge);
        cur = alignUp(cur + work_a_elems * @sizeOf(f32), 256);
        const off_work_b = cur;
        const work_b_elems = @max(n_p * d, n_img * d_proj);
        cur = alignUp(cur + work_b_elems * @sizeOf(f32), 256);

        var off_xq: u64 = 0;
        var off_xs: u64 = 0;
        if (self.quant_mode != .bf16) {
            const d_ff_pad: u64 = alignUp(d_ff, rht_block);
            const d_merge_pad: u64 = alignUp(d_merge, rht_block);
            off_xq = cur;
            const xq_bytes = @max(n_p * d_ff_pad, n_img * d_merge_pad);
            cur = alignUp(cur + xq_bytes, 256);
            off_xs = cur;
            const xs_elems = @max(n_p * (d_ff_pad / rht_block), n_img * (d_merge_pad / rht_block));
            cur = alignUp(cur + xs_elems * @sizeOf(f32), 256);
        }

        return .{
            .off_chw = off_chw,
            .off_x = off_x,
            .off_x_norm = off_x_norm,
            .off_work_a = off_work_a,
            .off_work_b = off_work_b,
            .off_xq = off_xq,
            .off_xs = off_xs,
            .total_bytes = cur,
        };
    }

    /// Encode one or more raw RGB images ephemerally: loads mmproj weights
    /// once into temporary VRAM (respecting `vram_ceiling_bytes`, optionally
    /// borrowing VRAM via `borrow`), encodes every image, copies embeddings to
    /// host, and immediately frees all vision VRAM.
    pub fn encodeBatch(
        self: *VisionEncoder,
        gpa: Allocator,
        io: std.Io,
        raw_images: []const image.RgbImage,
        stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
    ) Error![]EncodedImage {
        return self.encodeBatchWithProgress(gpa, io, raw_images, stream, borrow, null);
    }

    /// Like `encodeBatch`, reporting per-image progress via `on_progress` (`#188`).
    pub fn encodeBatchWithProgress(
        self: *VisionEncoder,
        gpa: Allocator,
        io: std.Io,
        raw_images: []const image.RgbImage,
        stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
        on_progress: ?image.VisionProgressHook,
    ) Error![]EncodedImage {
        if (raw_images.len == 0) return &.{};
        const total_imgs: u32 = @intCast(raw_images.len);
        if (on_progress) |cb| cb.report(0, total_imgs, false);

        // 1. CPU preprocess every image first so we know exact max scratch VRAM.
        const preprocs = try gpa.alloc(image.PreprocessedImage, raw_images.len);
        var pre_done: usize = 0;
        defer {
            for (preprocs[0..pre_done]) |*p| p.deinit(gpa);
            gpa.free(preprocs);
        }
        var max_patches: u32 = 0;
        for (raw_images, 0..) |rgb, i| {
            preprocs[i] = try image.preprocessQwen3Vl(gpa, rgb, self.preproc_opts);
            pre_done = i + 1;
            const n_p = preprocs[i].nTokens() * 4;
            if (n_p > max_patches) max_patches = n_p;
        }

        const scratch = self.scratchLayout(max_patches);
        const total_vram_need: u64 = alignUp(self.weights_bytes, 256) + scratch.total_bytes;

        // 2. Enforce strict <= 22 GiB total card VRAM ceiling (borrowing elastic slabs if needed).
        var borrowed = false;
        defer if (borrowed) {
            if (borrow) |hook| hook.release(false);
        };

        const safety_margin: u64 = 128 * 1024 * 1024;
        const used0 = try cuda.transfer.usedVramBytes();
        if (used0 + total_vram_need + safety_margin > self.vram_ceiling_bytes) {
            if (borrow) |hook| {
                const deficit = (used0 + total_vram_need + safety_margin) - self.vram_ceiling_bytes;
                if (hook.acquire(deficit)) borrowed = true;
            }
            try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, total_vram_need);
        }

        // 3. Allocate ephemeral device arena (weights + scratch), guaranteed freed on exit.
        const arena_dev = try cuda.memory.alloc(total_vram_need);
        defer cuda.memory.free(arena_dev) catch |err| log.warn("vision arena free failed: {t}", .{err});

        const weights_dev: DevicePtr = arena_dev;
        const scratch_dev: DevicePtr = arena_dev + alignUp(self.weights_bytes, 256);

        // 4. Stream BF16/F32 mmproj tensor data into `weights_dev` in 32 MiB chunks.
        try self.uploadWeights(gpa, io, weights_dev);

        // 5. Encode each image and copy `[nx*ny, d_proj]` F32 embeddings to host.
        const results = try gpa.alloc(EncodedImage, raw_images.len);
        var res_done: usize = 0;
        errdefer {
            for (results[0..res_done]) |*r| r.deinit(gpa);
            gpa.free(results);
        }

        for (preprocs, 0..) |pre, i| {
            if (on_progress) |cb| cb.report(@intCast(i), total_imgs, false);
            const embd = try self.runOne(gpa, weights_dev, scratch_dev, scratch, pre, stream);
            results[i] = .{
                .nx = pre.nx,
                .ny = pre.ny,
                .d_proj = self.d_proj,
                .embd = embd,
            };
            res_done = i + 1;
            if (on_progress) |cb| cb.report(@intCast(res_done), total_imgs, false);
        }

        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        return results;
    }

    /// Launches the fused GPU NV12 -> ROI crop -> bilinear resize -> Qwen3-VL CHW
    /// normalization kernel directly into `dst_chw` (`[3, out_h, out_w]` f32).
    pub fn launchNv12ResizeNormalize(
        self: *const VisionEncoder,
        y_dev: DevicePtr,
        uv_dev: DevicePtr,
        dst_chw: DevicePtr,
        src_w: u32,
        src_h: u32,
        y_pitch: u32,
        uv_pitch: u32,
        roi: ?ofa.RoiBox,
        out_w: u32,
        out_h: u32,
        color_matrix: ColorMatrix,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        const rx: u32 = if (roi) |r| r.x else 0;
        const ry: u32 = if (roi) |r| r.y else 0;
        const rw: u32 = if (roi) |r| r.width else src_w;
        const rh: u32 = if (roi) |r| r.height else src_h;
        const inv_std = [3]f32{
            1.0 / self.preproc_opts.std_dev[0],
            1.0 / self.preproc_opts.std_dev[1],
            1.0 / self.preproc_opts.std_dev[2],
        };
        try cuda.launch(self.fn_nv12_resize_norm, .{
            .grid = .{ .x = (out_w + 15) / 16, .y = (out_h + 15) / 16 },
            .block = .{ .x = 16, .y = 16 },
            .stream = stream,
        }, .{
            y_dev,
            uv_dev,
            dst_chw,
            src_w,
            src_h,
            y_pitch,
            uv_pitch,
            rx,
            ry,
            rw,
            rh,
            out_w,
            out_h,
            self.preproc_opts.mean[0],
            self.preproc_opts.mean[1],
            self.preproc_opts.mean[2],
            inv_std[0],
            inv_std[1],
            inv_std[2],
            @backingInt(color_matrix),
        });
    }

    /// Launches the fused GPU RGB8 -> ROI crop -> bilinear resize -> Qwen3-VL CHW
    /// normalization kernel directly into `dst_chw` (`[3, out_h, out_w]` f32).
    pub fn launchRgbResizeNormalize(
        self: *const VisionEncoder,
        rgb_dev: DevicePtr,
        dst_chw: DevicePtr,
        src_w: u32,
        src_h: u32,
        src_pitch: u32,
        roi: ?ofa.RoiBox,
        out_w: u32,
        out_h: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        const rx: u32 = if (roi) |r| r.x else 0;
        const ry: u32 = if (roi) |r| r.y else 0;
        const rw: u32 = if (roi) |r| r.width else src_w;
        const rh: u32 = if (roi) |r| r.height else src_h;
        const inv_std = [3]f32{
            1.0 / self.preproc_opts.std_dev[0],
            1.0 / self.preproc_opts.std_dev[1],
            1.0 / self.preproc_opts.std_dev[2],
        };
        try cuda.launch(self.fn_rgb_resize_norm, .{
            .grid = .{ .x = (out_w + 15) / 16, .y = (out_h + 15) / 16 },
            .block = .{ .x = 16, .y = 16 },
            .stream = stream,
        }, .{
            rgb_dev,
            dst_chw,
            src_w,
            src_h,
            src_pitch,
            rx,
            ry,
            rw,
            rh,
            out_w,
            out_h,
            self.preproc_opts.mean[0],
            self.preproc_opts.mean[1],
            self.preproc_opts.mean[2],
            inv_std[0],
            inv_std[1],
            inv_std[2],
        });
    }

    /// Ephemerally encodes a GPU-resident NV12 frame (with optional ROI crop)
    /// directly via `visionNv12ResizeNormalizeQwen3Vl` + ViT + projector, bypassing
    /// CPU `preprocessQwen3Vl` completely and releasing 100% of vision VRAM before return.
    pub fn encodeDeviceNv12(
        self: *VisionEncoder,
        gpa: Allocator,
        io: std.Io,
        y_dev: DevicePtr,
        uv_dev: DevicePtr,
        src_w: u32,
        src_h: u32,
        y_pitch: u32,
        uv_pitch: u32,
        roi: ?ofa.RoiBox,
        color_matrix: ColorMatrix,
        stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
    ) Error!EncodedImage {
        return self.encodeDeviceSurface(gpa, io, .{
            .nv12 = .{
                .y_dev = y_dev,
                .uv_dev = uv_dev,
                .y_pitch = y_pitch,
                .uv_pitch = uv_pitch,
                .color_matrix = color_matrix,
            },
        }, src_w, src_h, roi, stream, borrow);
    }

    /// Ephemerally encodes a GPU-resident interleaved RGB8 frame (with optional ROI crop)
    /// directly via `visionRgbResizeNormalizeQwen3Vl` + ViT + projector, releasing
    /// 100% of vision VRAM before return.
    pub fn encodeDeviceRgb(
        self: *VisionEncoder,
        gpa: Allocator,
        io: std.Io,
        rgb_dev: DevicePtr,
        src_w: u32,
        src_h: u32,
        src_pitch: u32,
        roi: ?ofa.RoiBox,
        stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
    ) Error!EncodedImage {
        return self.encodeDeviceSurface(gpa, io, .{
            .rgb = .{
                .rgb_dev = rgb_dev,
                .src_pitch = src_pitch,
            },
        }, src_w, src_h, roi, stream, borrow);
    }

    const DeviceSurface = union(enum) {
        nv12: struct {
            y_dev: DevicePtr,
            uv_dev: DevicePtr,
            y_pitch: u32,
            uv_pitch: u32,
            color_matrix: ColorMatrix,
        },
        rgb: struct {
            rgb_dev: DevicePtr,
            src_pitch: u32,
        },
    };

    fn encodeDeviceSurface(
        self: *VisionEncoder,
        gpa: Allocator,
        io: std.Io,
        surface: DeviceSurface,
        src_w: u32,
        src_h: u32,
        roi: ?ofa.RoiBox,
        stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
    ) Error!EncodedImage {
        const eff_w: u32 = if (roi) |r| r.width else src_w;
        const eff_h: u32 = if (roi) |r| r.height else src_h;
        if (src_w == 0 or src_h == 0 or eff_w == 0 or eff_h == 0) return error.InvalidImage;

        const factor = self.preproc_opts.patch_size * self.preproc_opts.merge_size;
        const target = image.smartResize(eff_w, eff_h, factor, self.preproc_opts.min_pixels, self.preproc_opts.max_pixels);
        const nx: u32 = target.width / factor;
        const ny: u32 = target.height / factor;
        const n_patches: u32 = nx * ny * 4;

        const scratch = self.scratchLayout(n_patches);
        const total_vram_need: u64 = alignUp(self.weights_bytes, 256) + scratch.total_bytes;

        var borrowed = false;
        defer if (borrowed) {
            if (borrow) |hook| hook.release(false);
        };

        const safety_margin: u64 = 128 * 1024 * 1024;
        const used0 = try cuda.transfer.usedVramBytes();
        if (used0 + total_vram_need + safety_margin > self.vram_ceiling_bytes) {
            if (borrow) |hook| {
                const deficit = (used0 + total_vram_need + safety_margin) - self.vram_ceiling_bytes;
                if (hook.acquire(deficit)) borrowed = true;
            }
            try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, total_vram_need);
        }

        const arena_dev = try cuda.memory.alloc(total_vram_need);
        defer cuda.memory.free(arena_dev) catch |err| log.warn("vision arena free failed: {t}", .{err});

        const weights_dev: DevicePtr = arena_dev;
        const scratch_dev: DevicePtr = arena_dev + alignUp(self.weights_bytes, 256);
        try self.uploadWeights(gpa, io, weights_dev);

        const d_chw = scratch_dev + scratch.off_chw;
        switch (surface) {
            .nv12 => |s| try self.launchNv12ResizeNormalize(
                s.y_dev,
                s.uv_dev,
                d_chw,
                src_w,
                src_h,
                s.y_pitch,
                s.uv_pitch,
                roi,
                target.width,
                target.height,
                s.color_matrix,
                stream,
            ),
            .rgb => |s| try self.launchRgbResizeNormalize(
                s.rgb_dev,
                d_chw,
                src_w,
                src_h,
                s.src_pitch,
                roi,
                target.width,
                target.height,
                stream,
            ),
        }

        const embd = try self.runFromDeviceChw(gpa, weights_dev, scratch_dev, scratch, nx, ny, stream);
        return .{
            .nx = nx,
            .ny = ny,
            .d_proj = self.d_proj,
            .embd = embd,
        };
    }

    fn openPath(io: std.Io, path: []const u8) Error!std.Io.File {
        if (std.Io.Dir.path.isAbsolute(path)) {
            return std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.ReadFailed;
        }
        return std.Io.Dir.cwd().openFile(io, path, .{}) catch return error.ReadFailed;
    }

    fn uploadWeights(self: *VisionEncoder, gpa: Allocator, io: std.Io, dst_dev: DevicePtr) Error!void {
        // Lazily cache `mmproj` weights in pinned host RAM on first vision call so
        // subsequent requests transfer via a single full-bandwidth PCIe DMA
        // (~35 ms in INT8 vs ~70 ms in BF16) with zero disk I/O and 0 MiB VRAM at rest.
        if (self.pinned_weights == null and self.host_weights_fallback == null) {
            if (cuda.memory.hostAlloc(@intCast(self.weights_bytes), .{})) |buf| {
                self.populateWeightBuffer(gpa, io, buf) catch |err| {
                    cuda.memory.freeHost(buf) catch |ferr| log.warn("vision freeHost after populate error failed: {t}", .{ferr});
                    return err;
                };
                self.pinned_weights = buf;
            } else |_| {
                if (self.quant_mode != .bf16) {
                    const buf = try gpa.alloc(u8, @intCast(self.weights_bytes));
                    self.populateWeightBuffer(gpa, io, buf) catch |err| {
                        gpa.free(buf);
                        return err;
                    };
                    self.host_weights_fallback = buf;
                }
            }
        }
        if (self.pinned_weights) |buf| {
            try cuda.memory.copyHtoD(dst_dev, buf);
            return;
        }
        if (self.host_weights_fallback) |buf| {
            try cuda.memory.copyHtoD(dst_dev, buf);
            return;
        }

        // Streaming BF16 fallback when pinned host memory is unavailable.
        const file = try openPath(io, self.path);
        defer file.close(io);

        const chunk_cap: usize = 32 * 1024 * 1024;
        const stage = try gpa.alloc(u8, @min(chunk_cap, self.weights_bytes));
        defer gpa.free(stage);

        var done: u64 = 0;
        while (done < self.weights_bytes) {
            const want: usize = @intCast(@min(@as(u64, stage.len), self.weights_bytes - done));
            _ = file.readPositionalAll(io, stage[0..want], self.data_offset + done) catch return error.ReadFailed;
            try cuda.memory.copyHtoD(dst_dev + done, stage[0..want]);
            done += want;
        }
    }

    fn populateWeightBuffer(self: *const VisionEncoder, gpa: Allocator, io: std.Io, dst: []u8) Error!void {
        const file = try openPath(io, self.path);
        defer file.close(io);

        if (self.quant_mode == .bf16) {
            var done: usize = 0;
            const chunk_cap: usize = 32 * 1024 * 1024;
            while (done < dst.len) {
                const want = @min(chunk_cap, dst.len - done);
                _ = file.readPositionalAll(io, dst[done .. done + want], self.data_offset + @as(u64, done)) catch return error.ReadFailed;
                done += want;
            }
            return;
        }

        // 1. Copy small F32/BF16 non-GEMM tensors verbatim (conv3d, pos_embd, LNs, biases).
        for (self.copy_spans) |sp| {
            const d0: usize = @intCast(sp.dst_off);
            const len: usize = @intCast(sp.bytes);
            _ = file.readPositionalAll(io, dst[d0 .. d0 + len], self.data_offset + sp.src_off) catch return error.ReadFailed;
        }

        // 2. Pack every ViT & projector GEMM weight matrix into [M, K_pad] i8 + [M] f32 scale
        //    (with optional block-128 Randomized Hadamard rotation `RHT128`).
        var max_src_bytes: u64 = 0;
        for (self.quant_mats) |qm| {
            if (qm.src_bytes > max_src_bytes) max_src_bytes = qm.src_bytes;
        }
        const stage = try gpa.alloc(u8, @intCast(max_src_bytes));
        defer gpa.free(stage);

        const do_rht = self.quant_mode == .int8_rht;
        const n_threads: usize = @min(@as(usize, 8), std.Thread.getCpuCount() catch 4);

        for (self.quant_mats) |qm| {
            const src_len: usize = @intCast(qm.src_bytes);
            _ = file.readPositionalAll(io, stage[0..src_len], self.data_offset + qm.src_off) catch return error.ReadFailed;

            const q0: usize = @intCast(qm.dst_q_off);
            const q_len: usize = @as(usize, qm.m_cols) * qm.k_pad;
            const s0: usize = @intCast(qm.dst_s_off);
            const n_blocks: usize = qm.k_pad / rht_block;
            const s_len: usize = @as(usize, qm.m_cols) * n_blocks * @sizeOf(f32);
            const dst_q: []i8 = @ptrCast(dst[q0 .. q0 + q_len]);
            const dst_s: []f32 = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(dst[s0 .. s0 + s_len])));

            packMatrixParallel(stage[0..src_len], qm.src_fmt, dst_q, dst_s, qm.m_cols, qm.k_dim, qm.k_pad, do_rht, n_threads);
        }
    }

    fn runOne(
        self: *const VisionEncoder,
        gpa: Allocator,
        w_dev: DevicePtr,
        s_dev: DevicePtr,
        scratch: ScratchLayout,
        pre: image.PreprocessedImage,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        try cuda.memory.copyHtoD(s_dev + scratch.off_chw, std.mem.sliceAsBytes(pre.chw));
        return self.runFromDeviceChw(gpa, w_dev, s_dev, scratch, pre.nx, pre.ny, stream);
    }

    fn runFromDeviceChw(
        self: *const VisionEncoder,
        gpa: Allocator,
        w_dev: DevicePtr,
        s_dev: DevicePtr,
        scratch: ScratchLayout,
        nx: u32,
        ny: u32,
        stream: ?cuda.Stream,
    ) Error![]f32 {
        const n_img: u32 = nx * ny;
        const n_patches: u32 = n_img * 4;
        const d: u32 = self.d_embd;
        const d_ff: u32 = self.d_ff;
        const d_merge: u32 = d * 4;
        const d_proj: u32 = self.d_proj;

        const d_chw = s_dev + scratch.off_chw;
        const d_x = s_dev + scratch.off_x;
        const d_x_norm = s_dev + scratch.off_x_norm;
        const d_work_a = s_dev + scratch.off_work_a;
        const d_work_b = s_dev + scratch.off_work_b;
        const d_xq = s_dev + scratch.off_xq;
        const d_xs = s_dev + scratch.off_xs;

        // 1. Patch Conv3D (w0 + w1) + bias + bilinear pos_embd + 2x2 spatial-merge order.
        try cuda.launch(self.fn_patch_embed, .{
            .grid = .{ .x = n_patches },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{
            d_chw,
            w_dev + self.offsets.patch_w0,
            w_dev + self.offsets.patch_w1,
            w_dev + self.offsets.patch_b,
            w_dev + self.offsets.pos_embd,
            d_x,
            nx,
            ny,
            d,
            self.pos_grid,
        });

        const kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.d_head)));

        // 2. 27 ViT transformer blocks.
        for (self.offsets.layers) |lyr| {
            // LN1 -> d_x_norm
            try cuda.launch(self.fn_layernorm, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{
                d_x,
                w_dev + lyr.ln1_w,
                w_dev + lyr.ln1_b,
                d_x_norm,
                d,
                self.eps,
            });

            // QKV GEMM: [n_patches, 1152] @ [3456, 1152]^T + qkv_b -> d_work_a
            try self.launchGemm(d_x_norm, w_dev + lyr.qkv_w, w_dev + lyr.qkv_s, w_dev + lyr.qkv_b, 0, d_work_a, d_xq, d_xs, n_patches, 3 * d, d, 0, stream);

            // 2D Vision RoPE in-place on Q and K in d_work_a.
            try cuda.launch(self.fn_rope_2d, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{
                d_work_a,
                nx,
                self.n_head,
            });

            // Bidirectional Tensor Core FlashAttention -> d_work_b [n_patches, 1152]
            try cuda.launch(self.fn_flash_attn, .{
                .grid = .{ .x = (n_patches + 63) / 64, .y = self.n_head },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{
                d_work_a,
                d_work_b,
                n_patches,
                self.n_head,
                kq_scale,
            });

            // Attention output proj + residual add: d_x = d_work_b @ o_w^T + o_b + d_x
            try self.launchGemm(d_work_b, w_dev + lyr.o_w, w_dev + lyr.o_s, w_dev + lyr.o_b, d_x, d_x, d_xq, d_xs, n_patches, d, d, 2, stream);

            // LN2 -> d_x_norm
            try cuda.launch(self.fn_layernorm, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{
                d_x,
                w_dev + lyr.ln2_w,
                w_dev + lyr.ln2_b,
                d_x_norm,
                d,
                self.eps,
            });

            // FFN up + GELU(tanh) -> d_work_a [n_patches, 4304]
            try self.launchGemm(d_x_norm, w_dev + lyr.ffn_up_w, w_dev + lyr.ffn_up_s, w_dev + lyr.ffn_up_b, 0, d_work_a, d_xq, d_xs, n_patches, d_ff, d, 1, stream);

            // FFN down + residual add: d_x = d_work_a @ ffn_down_w^T + ffn_down_b + d_x
            try self.launchGemm(d_work_a, w_dev + lyr.ffn_down_w, w_dev + lyr.ffn_down_s, w_dev + lyr.ffn_down_b, d_x, d_x, d_xq, d_xs, n_patches, d, d_ff, 2, stream);
        }

        // 3. Post-LayerNorm (`v.post_ln`) on `[n_patches, 1152]` -> `d_x_norm`.
        // Since patches are already in 2x2 spatial-merge order, reinterpreting
        // `d_x_norm` as `[n_img, 4 * 1152 = 4608]` performs the 2x2 merge for free!
        try cuda.launch(self.fn_layernorm, .{
            .grid = .{ .x = n_patches },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{
            d_x,
            w_dev + self.offsets.post_ln_w,
            w_dev + self.offsets.post_ln_b,
            d_x_norm,
            d,
            self.eps,
        });

        // 4. Multimodal MLP projector: `mm.0` (4608 -> 4608) + GELU -> `mm.2` (4608 -> 2048).
        try self.launchGemm(d_x_norm, w_dev + self.offsets.mm0_w, w_dev + self.offsets.mm0_s, w_dev + self.offsets.mm0_b, 0, d_work_a, d_xq, d_xs, n_img, d_merge, d_merge, 1, stream);
        try self.launchGemm(d_work_a, w_dev + self.offsets.mm2_w, w_dev + self.offsets.mm2_s, w_dev + self.offsets.mm2_b, 0, d_work_b, d_xq, d_xs, n_img, d_proj, d_merge, 0, stream);

        // 5. Copy `[n_img, d_proj]` F32 embeddings back to host.
        if (stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        const out = try gpa.alloc(f32, @as(usize, n_img) * d_proj);
        errdefer gpa.free(out);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), d_work_b);
        return out;
    }

    fn launchGemm(
        self: *const VisionEncoder,
        x: DevicePtr,
        w: DevicePtr,
        w_scale: DevicePtr,
        bias: DevicePtr,
        residual: DevicePtr,
        out: DevicePtr,
        scratch_xq: DevicePtr,
        scratch_xs: DevicePtr,
        n_rows: u32,
        m_cols: u32,
        k_dim: u32,
        epilogue: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        if (self.quant_mode == .bf16) {
            try cuda.launch(self.fn_gemm_bf16, .{
                .grid = .{ .x = (m_cols + 63) / 64, .y = (n_rows + 63) / 64 },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{
                x,
                w,
                bias,
                residual,
                out,
                n_rows,
                m_cols,
                k_dim,
                epilogue,
            });
            return;
        }

        const k_pad: u32 = alignUp32(k_dim, rht_block);
        const do_rht: u32 = if (self.quant_mode == .int8_rht) 1 else 0;
        try cuda.launch(self.fn_quant_act_rht, .{
            .grid = .{ .x = n_rows },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{
            x,
            scratch_xq,
            scratch_xs,
            k_dim,
            k_pad,
            do_rht,
        });

        try cuda.launch(self.fn_gemm_int8, .{
            .grid = .{ .x = (m_cols + 127) / 128, .y = (n_rows + 63) / 64 },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{
            scratch_xq,
            scratch_xs,
            w,
            w_scale,
            bias,
            residual,
            out,
            n_rows,
            m_cols,
            k_pad,
            epilogue,
        });
    }
};

fn readElemF32(src: []const u8, fmt: SrcFormat, idx: usize) f32 {
    return switch (fmt) {
        .bf16 => {
            const raw = std.mem.readInt(u16, src[idx * 2 ..][0..2], .little);
            return @bitCast(@as(u32, raw) << 16);
        },
        .f16 => {
            const raw = std.mem.readInt(u16, src[idx * 2 ..][0..2], .little);
            return @floatCast(@as(f16, @bitCast(raw)));
        },
        .f32 => {
            const raw = std.mem.readInt(u32, src[idx * 4 ..][0..4], .little);
            return @bitCast(raw);
        },
    };
}

fn packMatrixRows(
    src: []const u8,
    fmt: SrcFormat,
    dst_q: []i8,
    dst_s: []f32,
    row_start: u32,
    row_end: u32,
    k_dim: u32,
    k_pad: u32,
    do_rht: bool,
) void {
    var blk: [rht_block]f32 = undefined;
    const n_blocks: usize = k_pad / rht_block;

    var r: u32 = row_start;
    while (r < row_end) : (r += 1) {
        const src_row_off: usize = @as(usize, r) * k_dim;
        const q_row = dst_q[@as(usize, r) * k_pad ..][0..k_pad];
        const s_row = dst_s[@as(usize, r) * n_blocks ..][0..n_blocks];

        for (0..n_blocks) |b| {
            const base = b * rht_block;
            for (0..rht_block) |i| {
                const c = base + i;
                blk[i] = if (c < k_dim) readElemF32(src, fmt, src_row_off + c) else 0.0;
            }
            if (do_rht) rht128Cpu(&blk);
            var max_abs: f32 = 0.0;
            for (0..rht_block) |i| {
                const a = @abs(blk[i]);
                if (a > max_abs) max_abs = a;
            }
            const scale: f32 = if (max_abs > 0.0) max_abs / 127.0 else 1.0;
            const inv_scale: f32 = if (max_abs > 0.0) 127.0 / max_abs else 0.0;
            s_row[b] = scale;

            for (0..rht_block) |i| {
                const clamped = std.math.clamp(@round(blk[i] * inv_scale), -127.0, 127.0);
                q_row[base + i] = @intFromFloat(clamped);
            }
        }
    }
}

fn packMatrixParallel(
    src: []const u8,
    fmt: SrcFormat,
    dst_q: []i8,
    dst_s: []f32,
    m_cols: u32,
    k_dim: u32,
    k_pad: u32,
    do_rht: bool,
    max_threads: usize,
) void {
    const workers: usize = if (m_cols >= 512 and max_threads > 1) @min(max_threads, 8) else 1;
    if (workers <= 1) {
        packMatrixRows(src, fmt, dst_q, dst_s, 0, m_cols, k_dim, k_pad, do_rht);
        return;
    }

    var threads: [8]?std.Thread = @splat(null);
    const chunk: u32 = (m_cols + @as(u32, @intCast(workers)) - 1) / @as(u32, @intCast(workers));
    for (1..workers) |t| {
        const r0: u32 = @intCast(t * chunk);
        if (r0 >= m_cols) break;
        const r1: u32 = @min(m_cols, r0 + chunk);
        threads[t] = std.Thread.spawn(.{}, packMatrixRows, .{
            src, fmt, dst_q, dst_s, r0, r1, k_dim, k_pad, do_rht,
        }) catch null;
        if (threads[t] == null) {
            packMatrixRows(src, fmt, dst_q, dst_s, r0, r1, k_dim, k_pad, do_rht);
        }
    }
    packMatrixRows(src, fmt, dst_q, dst_s, 0, @min(m_cols, chunk), k_dim, k_pad, do_rht);
    for (1..workers) |t| {
        if (threads[t]) |th| th.join();
    }
}

test "vision rht128 is orthogonal and preserves inner products" {
    var x: [rht_block]f32 = undefined;
    var w: [rht_block]f32 = undefined;
    var s: u32 = 0x1234_5678;
    for (0..rht_block) |i| {
        s = s *% 1664525 +% 1013904223;
        x[i] = (@as(f32, @floatFromInt(s >> 8)) / 16777216.0 - 0.5) * 2.0;
        s = s *% 1664525 +% 1013904223;
        w[i] = (@as(f32, @floatFromInt(s >> 8)) / 16777216.0 - 0.5) * 2.0;
    }
    // Inject a strong channel outlier like ViT/projector activations.
    x[17] = 45.0;

    var dot_orig: f64 = 0;
    var norm_orig: f64 = 0;
    for (0..rht_block) |i| {
        dot_orig += @as(f64, x[i]) * @as(f64, w[i]);
        norm_orig += @as(f64, x[i]) * @as(f64, x[i]);
    }

    var x_rot = x;
    var w_rot = w;
    rht128Cpu(&x_rot);
    rht128Cpu(&w_rot);

    var dot_rot: f64 = 0;
    var norm_rot: f64 = 0;
    var max_rot: f32 = 0;
    for (0..rht_block) |i| {
        dot_rot += @as(f64, x_rot[i]) * @as(f64, w_rot[i]);
        norm_rot += @as(f64, x_rot[i]) * @as(f64, x_rot[i]);
        max_rot = @max(max_rot, @abs(x_rot[i]));
    }

    try std.testing.expectApproxEqAbs(dot_orig, dot_rot, 1e-4);
    try std.testing.expectApproxEqAbs(norm_orig, norm_rot, 1e-3);
    // Outlier 45.0 must be compressed by ~sqrt(128) = 11.3x (< 6.0 peak).
    try std.testing.expect(max_rot < 6.0);
}

test "vision rht128 + INT8 beats plain INT8 under ViT channel outliers" {
    const k_dim: u32 = 256;
    const m_cols: u32 = 16;
    var w_f32: [m_cols * k_dim]f32 = undefined;
    var w_bf16: [m_cols * k_dim * 2]u8 = undefined;
    var x_f32: [k_dim]f32 = undefined;
    var s: u32 = 0xCAFE_BABE;

    for (0..k_dim) |k| {
        s = s *% 1664525 +% 1013904223;
        x_f32[k] = (@as(f32, @floatFromInt(s >> 8)) / 16777216.0 - 0.5) * 1.0;
    }
    x_f32[7] = 60.0;
    x_f32[141] = -55.0;

    for (0..m_cols) |m| {
        for (0..k_dim) |k| {
            s = s *% 1664525 +% 1013904223;
            const v: f32 = (@as(f32, @floatFromInt(s >> 8)) / 16777216.0 - 0.5) * 0.5;
            const bf: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
            std.mem.writeInt(u16, w_bf16[(m * k_dim + k) * 2 ..][0..2], bf, .little);
            w_f32[m * k_dim + k] = @bitCast(@as(u32, bf) << 16);
        }
    }

    var ref_y: [m_cols]f32 = undefined;
    for (0..m_cols) |m| {
        var acc: f32 = 0;
        for (0..k_dim) |k| acc += x_f32[k] * w_f32[m * k_dim + k];
        ref_y[m] = acc;
    }

    const eval_mode = struct {
        fn mse(w_bytes: []const u8, x_in: []const f32, ref: []const f32, do_rht: bool) f64 {
            const n_blocks: usize = k_dim / rht_block;
            var w_q: [m_cols * k_dim]i8 = undefined;
            var w_s: [m_cols * n_blocks]f32 = undefined;
            packMatrixRows(w_bytes, .bf16, &w_q, &w_s, 0, m_cols, k_dim, k_dim, do_rht);

            var x_q: [k_dim]i8 = undefined;
            var x_s: [n_blocks]f32 = undefined;
            for (0..n_blocks) |b| {
                const base = b * rht_block;
                var blk: [rht_block]f32 = x_in[base .. base + rht_block][0..rht_block].*;
                if (do_rht) rht128Cpu(&blk);
                var xmax: f32 = 0;
                for (blk) |v| xmax = @max(xmax, @abs(v));
                x_s[b] = xmax / 127.0;
                const inv_xs = 127.0 / xmax;
                for (0..rht_block) |i| {
                    x_q[base + i] = @intFromFloat(std.math.clamp(@round(blk[i] * inv_xs), -127.0, 127.0));
                }
            }

            var err_sq: f64 = 0;
            for (0..m_cols) |m| {
                var got: f32 = 0;
                for (0..n_blocks) |b| {
                    const base = b * rht_block;
                    var acc: i32 = 0;
                    for (0..rht_block) |i| acc += @as(i32, x_q[base + i]) * @as(i32, w_q[m * k_dim + base + i]);
                    got += @as(f32, @floatFromInt(acc)) * x_s[b] * w_s[m * n_blocks + b];
                }
                const d = @as(f64, got - ref[m]);
                err_sq += d * d;
            }
            return err_sq / @as(f64, m_cols);
        }
    }.mse;

    const mse_plain = eval_mode(&w_bf16, &x_f32, &ref_y, false);
    const mse_rht = eval_mode(&w_bf16, &x_f32, &ref_y, true);
    try std.testing.expect(mse_rht < mse_plain * 0.25);
}
