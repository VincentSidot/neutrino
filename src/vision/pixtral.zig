//! Ephemeral double-buffered layer-streamed Pixtral Vision encoder for
//! NemoChonk-Nano-95B-A7B (`Mistral Large 5`, `#128`).
//!
//! Architecture (verified against `params.json` + HuggingFace `PixtralVisionModel`
//! + `Mistral3PatchMerger`):
//! - `vision_encoder.patch_conv.weight`: `[2048, 3, 14, 14]` BF16, stride 14
//! - `vision_encoder.ln_pre.weight`: `[2048]` RMSNorm (`eps = 1e-5`)
//! - `30` transformer layers (`hidden = 2048`, `16` heads x `head_dim = 128`,
//!   Mistral-native interleaved 2D axial RoPE `theta = 10000`, bidirectional
//!   FlashAttention, SwiGLU `6144`, zero biases)
//! - `pre_mm_projector_norm.weight`: `[2048]` RMSNorm (`eps = 1e-5`)
//! - `patch_merger.merging_layer.weight`: `[2048, 8192]` (`F.unfold` 2x2 merge)
//! - `vision_language_adapter.w_in` `[3072, 2048]` -> `gelu_tanh` -> `w_out` `[3072, 3072]`
//!
//! Memory & VRAM contract:
//! - **0 MiB VRAM at rest**: `open()` only `mmap`s the Safetensors index/shards
//!   (via `#127` `weights.safetensors_loader`) and loads the compiled NVPTX
//!   kernel module (`pixtral_vision_kernel_image`).
//! - **Double-buffered layer streaming**: during `encodeBatch()`, allocates two
//!   `55.3 MiB` GPU weight slots (`110.6 MiB` total) overlapped on a dedicated
//!   `.non_blocking` `copy_stream` while `#127` `QuantPool` quantizes layer `L+1`
//!   (`BF16 -> Q8_0`) into pinned host staging RAM. Total peak VRAM during a
//!   standard image encode is `~135–300 MiB` — zero eviction of NemoChonk's hot
//!   expert slabs — and returns strictly to `0 MiB` before returning.

const std = @import("std");
const log = std.log.scoped(.pixtral_vision);
const cuda = @import("cuda");
const weights = @import("weights");
const image = @import("image.zig");
const encoder = @import("encoder.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsLoader = weights.safetensors_loader.SafetensorsLoader;
const QuantPool = weights.safetensors_loader.QuantPool;

const pixtral_kernel_image: [:0]const u8 = @embedFile("pixtral_vision_kernel_image");

/// Hard card-wide VRAM ceiling (`22 GiB`, desktop safety).
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;

/// Pixtral encoder architectural constants for NemoChonk-Nano-95B-A7B.
pub const n_layers: u32 = 30;
/// ViT hidden width (`16` heads × `128` head_dim).
pub const d_model: u32 = 2048;
/// ViT SwiGLU FFN intermediate width.
pub const d_ff: u32 = 6144;
/// Number of attention heads (`head_dim = 128`).
pub const n_heads: u32 = 16;
/// Attention head dimension (`d_model / n_heads`).
pub const head_dim: u32 = 128;
/// Projected LLM embedding dimension (`NemoChonk dim = 3072`).
pub const d_proj: u32 = 3072;
/// Patch convolution size (`14x14`).
pub const patch_size: u32 = 14;
/// Spatial merge factor (`2x2` patches -> 1 visual token, effective grid stride = 28).
pub const spatial_merge_size: u32 = 2;
/// RMSNorm epsilon (`1e-5`).
pub const norm_eps: f32 = 1e-5;
/// Tekken v15 `[IMG]` placeholder token ID replaced with visual embeddings.
pub const image_token_id: u32 = 10;
/// Tekken v15 `[IMG_BREAK]` row-separator token ID.
pub const image_break_token_id: u32 = 12;
/// Tekken v15 `[IMG_END]` end-of-image token ID.
pub const image_end_token_id: u32 = 13;

/// GEMM compute precision over `Q8_0` weights (`1.65 GiB` total, `55.3 MiB`/layer).
pub const PrecisionMode = enum {
    /// `Q8_0` weights dequantized on-the-fly in SMEM to TF32 Tensor Cores
    /// (`mma.sync.aligned.m16n8k8`, `cos >= 0.9998` vs PyTorch FP32).
    q8_tf32,
    /// `Q8_0` weights × dynamic `Q8_0` activations on shared `#124` `ops.imma_gemm`
    /// `IMMA.16832` INT8 Tensor Cores (`142 TOPS` peak).
    q8_imma,
};

/// Errors returned by `PixtralEncoder`.
pub const Error = error{
    OutOfMemory,
    MissingTensor,
    InvalidTensorShape,
    VramLimitExceeded,
} || cuda.Error || weights.safetensors_loader.Error || image.Error;

/// Optional host-side intermediate tensor captures for numerical parity testing.
pub const CaptureHooks = struct {
    /// `[n_patches * 2048]` F32 output right after `patch_conv` + `ln_pre`.
    after_patch_conv: ?[]f32 = null,
    /// `[n_patches * 2048]` F32 output right after transformer layer 0.
    after_layer_0: ?[]f32 = null,
    /// `[n_patches * 2048]` F32 output right after transformer layer 29.
    after_layer_29: ?[]f32 = null,
    /// `[n_tokens * 2048]` F32 output right after `patch_merger.merging_layer`.
    after_merger: ?[]f32 = null,
};

/// Encoded visual embeddings returned by `PixtralEncoder` (shares `EncodedImage`).
pub const EncodedImage = encoder.EncodedImage;
/// Optional VRAM lease / borrow callback (`cuda.transfer.ResourceHook`).
pub const VramBorrowHook = encoder.VramBorrowHook;

fn alignUp(v: usize, a: usize) usize {
    return std.mem.alignForward(usize, v, a);
}

const LayerSlotLayout = struct {
    off_attn_norm: usize,
    off_ffn_norm: usize,
    off_wq: usize,
    off_wk: usize,
    off_wv: usize,
    off_wo: usize,
    off_w1: usize,
    off_w3: usize,
    off_w2: usize,
    total_bytes: usize,

    fn compute() LayerSlotLayout {
        const q8_2048 = weights.safetensors_loader.q8RowBytes(d_model);
        const q8_6144 = weights.safetensors_loader.q8RowBytes(d_ff);
        const mat_2048x2048 = @as(usize, d_model) * q8_2048;
        const mat_6144x2048 = @as(usize, d_ff) * q8_2048;
        const mat_2048x6144 = @as(usize, d_model) * q8_6144;
        const norm_bytes = @as(usize, d_model) * @sizeOf(f32);

        var cur: usize = 0;
        const off_attn_norm = cur;
        cur = alignUp(cur + norm_bytes, 256);
        const off_ffn_norm = cur;
        cur = alignUp(cur + norm_bytes, 256);
        const off_wq = cur;
        cur = alignUp(cur + mat_2048x2048, 256);
        const off_wk = cur;
        cur = alignUp(cur + mat_2048x2048, 256);
        const off_wv = cur;
        cur = alignUp(cur + mat_2048x2048, 256);
        const off_wo = cur;
        cur = alignUp(cur + mat_2048x2048, 256);
        const off_w1 = cur;
        cur = alignUp(cur + mat_6144x2048, 256);
        const off_w3 = cur;
        cur = alignUp(cur + mat_6144x2048, 256);
        const off_w2 = cur;
        cur = alignUp(cur + mat_2048x6144, 256);

        return .{
            .off_attn_norm = off_attn_norm,
            .off_ffn_norm = off_ffn_norm,
            .off_wq = off_wq,
            .off_wk = off_wk,
            .off_wv = off_wv,
            .off_wo = off_wo,
            .off_w1 = off_w1,
            .off_w3 = off_w3,
            .off_w2 = off_w2,
            .total_bytes = cur,
        };
    }
};

const PatchSlotLayout = struct {
    off_patch_w: usize,
    off_ln_pre: usize,
    total_bytes: usize,

    fn compute() PatchSlotLayout {
        const w_bytes: usize = @as(usize, d_model) * 3 * patch_size * patch_size * 2;
        const norm_bytes: usize = @as(usize, d_model) * @sizeOf(f32);
        var cur: usize = 0;
        const off_patch_w = cur;
        cur = alignUp(cur + w_bytes, 256);
        const off_ln_pre = cur;
        cur = alignUp(cur + norm_bytes, 256);
        return .{ .off_patch_w = off_patch_w, .off_ln_pre = off_ln_pre, .total_bytes = cur };
    }
};

const ProjSlotLayout = struct {
    off_pre_norm: usize,
    off_merge_w: usize,
    off_w_in: usize,
    off_w_out: usize,
    total_bytes: usize,

    fn compute() ProjSlotLayout {
        const norm_bytes: usize = @as(usize, d_model) * @sizeOf(f32);
        const merge_bytes: usize = @as(usize, d_model) * weights.safetensors_loader.q8RowBytes(d_model * 4);
        const w_in_bytes: usize = @as(usize, d_proj) * weights.safetensors_loader.q8RowBytes(d_model);
        const w_out_bytes: usize = @as(usize, d_proj) * weights.safetensors_loader.q8RowBytes(d_proj);

        var cur: usize = 0;
        const off_pre_norm = cur;
        cur = alignUp(cur + norm_bytes, 256);
        const off_merge_w = cur;
        cur = alignUp(cur + merge_bytes, 256);
        const off_w_in = cur;
        cur = alignUp(cur + w_in_bytes, 256);
        const off_w_out = cur;
        cur = alignUp(cur + w_out_bytes, 256);
        return .{
            .off_pre_norm = off_pre_norm,
            .off_merge_w = off_merge_w,
            .off_w_in = off_w_in,
            .off_w_out = off_w_out,
            .total_bytes = cur,
        };
    }
};

const layer_layout = LayerSlotLayout.compute();
const patch_layout = PatchSlotLayout.compute();
const proj_layout = ProjSlotLayout.compute();
const weight_slot_bytes: usize = @max(layer_layout.total_bytes, @max(patch_layout.total_bytes, proj_layout.total_bytes));

const ScratchLayout = struct {
    off_chw: usize,
    off_h: usize,
    off_x_norm: usize,
    // Aliased Attention / FFN / Projector working memory
    off_q: usize,
    off_k: usize,
    off_v: usize,
    off_attn_out: usize,
    off_ffn_gate: usize,
    off_ffn_up: usize,
    off_unfolded: usize,
    off_merged: usize,
    off_proj_mid: usize,
    off_proj_out: usize,
    // Optional Q8_0 activation buffers (used in `.q8_imma` mode)
    off_x_q8: usize,
    off_x_sc: usize,
    total_bytes: usize,

    fn compute(max_patches: u32, precision: PrecisionMode) ScratchLayout {
        const np: usize = max_patches;
        const nt: usize = np / 4;
        const d: usize = d_model;
        const ff: usize = d_ff;

        var cur: usize = 0;
        const off_chw = cur;
        cur = alignUp(cur + np * 3 * patch_size * patch_size * @sizeOf(f32), 256);
        const off_h = cur;
        cur = alignUp(cur + np * d * @sizeOf(f32), 256);
        const off_x_norm = cur;
        cur = alignUp(cur + np * d * @sizeOf(f32), 256);

        const union_base = cur;

        // Union A: Attention (`Q`, `K`, `V`, `attn_out`)
        var u_attn = union_base;
        const off_q = u_attn;
        u_attn = alignUp(u_attn + np * d * @sizeOf(f32), 256);
        const off_k = u_attn;
        u_attn = alignUp(u_attn + np * d * @sizeOf(f32), 256);
        const off_v = u_attn;
        u_attn = alignUp(u_attn + np * d * @sizeOf(f32), 256);
        const off_attn_out = u_attn;
        u_attn = alignUp(u_attn + np * d * @sizeOf(f32), 256);

        // Union B: FFN (`gate`, `up`)
        var u_ffn = union_base;
        const off_ffn_gate = u_ffn;
        u_ffn = alignUp(u_ffn + np * ff * @sizeOf(f32), 256);
        const off_ffn_up = u_ffn;
        u_ffn = alignUp(u_ffn + np * ff * @sizeOf(f32), 256);

        // Union C: Projector (`unfolded [nt, 8192]`, `merged [nt, 2048]`, `proj_mid [nt, 3072]`, `proj_out [nt, 3072]`)
        var u_proj = union_base;
        const off_unfolded = u_proj;
        u_proj = alignUp(u_proj + nt * (d * 4) * @sizeOf(f32), 256);
        const off_merged = u_proj;
        u_proj = alignUp(u_proj + nt * d * @sizeOf(f32), 256);
        const off_proj_mid = u_proj;
        u_proj = alignUp(u_proj + nt * d_proj * @sizeOf(f32), 256);
        const off_proj_out = u_proj;
        u_proj = alignUp(u_proj + nt * d_proj * @sizeOf(f32), 256);

        cur = @max(u_attn, @max(u_ffn, u_proj));

        var off_x_q8: usize = 0;
        var off_x_sc: usize = 0;
        if (precision == .q8_imma) {
            const max_q8_elems = @max(np * ff, nt * (d * 4));
            off_x_q8 = cur;
            cur = alignUp(cur + max_q8_elems, 256);
            off_x_sc = cur;
            cur = alignUp(cur + (max_q8_elems / 32) * @sizeOf(f32), 256);
        }

        return .{
            .off_chw = off_chw,
            .off_h = off_h,
            .off_x_norm = off_x_norm,
            .off_q = off_q,
            .off_k = off_k,
            .off_v = off_v,
            .off_attn_out = off_attn_out,
            .off_ffn_gate = off_ffn_gate,
            .off_ffn_up = off_ffn_up,
            .off_unfolded = off_unfolded,
            .off_merged = off_merged,
            .off_proj_mid = off_proj_mid,
            .off_proj_out = off_proj_out,
            .off_x_q8 = off_x_q8,
            .off_x_sc = off_x_sc,
            .total_bytes = cur,
        };
    }
};

const LayerTensorRefs = struct {
    attn_norm: []const u8,
    ffn_norm: []const u8,
    wq: []const u8,
    wk: []const u8,
    wv: []const u8,
    wo: []const u8,
    w1: []const u8,
    w3: []const u8,
    w2: []const u8,
};

/// Ephemeral double-buffered layer-streamed Pixtral Vision encoder (`0 MiB` VRAM at rest).
pub const PixtralEncoder = struct {
    gpa: Allocator,
    io: std.Io,
    loader: SafetensorsLoader,
    quant_pool: *QuantPool,
    precision: PrecisionMode,
    preproc_opts: image.PreprocessOpts,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,

    // Zero-copy mmap tensor byte slices resolved once at `open()`.
    patch_conv_w: []const u8,
    ln_pre_w: []const u8,
    pre_proj_norm_w: []const u8,
    merge_w: []const u8,
    w_in: []const u8,
    w_out: []const u8,
    layers: [n_layers]LayerTensorRefs,

    // Compiled NVPTX module & kernel handles (`0 MiB` weight VRAM).
    module: cuda.Module,
    fn_patch_conv: cuda.Function,
    fn_rms_norm: cuda.Function,
    fn_quant_q8: cuda.Function,
    fn_gemm_imma32: cuda.Function,
    fn_gemm_imma64: cuda.Function,
    fn_gemm_tf32: cuda.Function,
    fn_rope_2d: cuda.Function,
    fn_flash_attn: cuda.Function,
    fn_swiglu: cuda.Function,
    fn_add: cuda.Function,
    fn_unfold: cuda.Function,

    /// Active VRAM currently leased during `encodeBatch` (`0` at rest!).
    active_vram_bytes: std.atomic.Value(u64) = .init(0),
    /// Peak ephemeral VRAM observed during the most recent `encodeBatch` call.
    last_peak_vram_bytes: u64 = 0,
    /// Wall-clock duration in ms of the most recent `encodeBatch` call.
    last_encode_ms: f64 = 0.0,

    /// Probes `model_dir` to check whether NemoChonk Pixtral vision weights exist
    /// (zero VRAM allocated; opens and closes the safetensors header only).
    pub fn hasPixtralWeights(gpa: Allocator, io: std.Io, model_dir: []const u8) bool {
        var ldr = SafetensorsLoader.open(gpa, io, model_dir) catch return false;
        defer ldr.deinit();
        return ldr.contains("vision_encoder.patch_conv.weight") and
            ldr.contains("patch_merger.merging_layer.weight") and
            ldr.contains("vision_language_adapter.w_out.weight");
    }

    /// Opens the Pixtral vision checkpoint from `model_dir` (or direct shard 3 path)
    /// and loads the compiled NVPTX kernels. Holds **0 MiB VRAM** and **0 MiB pinned RAM** at rest.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        model_path: []const u8,
        precision: PrecisionMode,
        num_quant_threads: usize,
    ) Error!PixtralEncoder {
        var loader = try SafetensorsLoader.open(gpa, io, model_path);
        errdefer loader.deinit();

        const get_bf16 = struct {
            fn f(ldr: *const SafetensorsLoader, name: []const u8, expected_bytes: usize) Error![]const u8 {
                const ts = ldr.getTensor(name) catch |err| switch (err) {
                    error.TensorNotFound => return error.MissingTensor,
                    else => |e| return e,
                };
                if (ts.info.dtype != .bf16 or ts.bytes.len != expected_bytes) {
                    return error.InvalidTensorShape;
                }
                return ts.bytes;
            }
        }.f;

        const patch_conv_w = try get_bf16(&loader, "vision_encoder.patch_conv.weight", @as(usize, d_model) * 3 * patch_size * patch_size * 2);
        const ln_pre_w = try get_bf16(&loader, "vision_encoder.ln_pre.weight", @as(usize, d_model) * 2);
        const pre_proj_norm_w = try get_bf16(&loader, "pre_mm_projector_norm.weight", @as(usize, d_model) * 2);
        const merge_w = try get_bf16(&loader, "patch_merger.merging_layer.weight", @as(usize, d_model) * d_model * 4 * 2);
        const w_in = try get_bf16(&loader, "vision_language_adapter.w_in.weight", @as(usize, d_proj) * d_model * 2);
        const w_out = try get_bf16(&loader, "vision_language_adapter.w_out.weight", @as(usize, d_proj) * d_proj * 2);

        var layers: [n_layers]LayerTensorRefs = undefined;
        var name_buf: [96]u8 = undefined;
        for (0..n_layers) |il| {
            const norm_b = @as(usize, d_model) * 2;
            const attn_b = @as(usize, d_model) * d_model * 2;
            const ffn_b = @as(usize, d_ff) * d_model * 2;

            const n_an = std.mem.print(&name_buf, "vision_encoder.transformer.layers.{d}.attention_norm.weight", .{il}) catch return error.MissingTensor;
            const attn_norm = try get_bf16(&loader, n_an, norm_b);
            const n_fn = std.mem.print(&name_buf, "vision_encoder.transformer.layers.{d}.ffn_norm.weight", .{il}) catch return error.MissingTensor;
            const ffn_norm = try get_bf16(&loader, n_fn, norm_b);
            const n_wq = std.mem.print(&name_buf, "vision_encoder.transformer.layers.{d}.attention.wq.weight", .{il}) catch return error.MissingTensor;
            const wq = try get_bf16(&loader, n_wq, attn_b);
            const n_wk = std.mem.print(&name_buf, "vision_encoder.transformer.layers.{d}.attention.wk.weight", .{il}) catch return error.MissingTensor;
            const wk = try get_bf16(&loader, n_wk, attn_b);
            const n_wv = std.mem.print(&name_buf, "vision_encoder.transformer.layers.{d}.attention.wv.weight", .{il}) catch return error.MissingTensor;
            const wv = try get_bf16(&loader, n_wv, attn_b);
            const n_wo = std.mem.print(&name_buf, "vision_encoder.transformer.layers.{d}.attention.wo.weight", .{il}) catch return error.MissingTensor;
            const wo = try get_bf16(&loader, n_wo, attn_b);
            const n_w1 = std.mem.print(&name_buf, "vision_encoder.transformer.layers.{d}.feed_forward.w1.weight", .{il}) catch return error.MissingTensor;
            const w1 = try get_bf16(&loader, n_w1, ffn_b);
            const n_w3 = std.mem.print(&name_buf, "vision_encoder.transformer.layers.{d}.feed_forward.w3.weight", .{il}) catch return error.MissingTensor;
            const w3 = try get_bf16(&loader, n_w3, ffn_b);
            const n_w2 = std.mem.print(&name_buf, "vision_encoder.transformer.layers.{d}.feed_forward.w2.weight", .{il}) catch return error.MissingTensor;
            const w2 = try get_bf16(&loader, n_w2, ffn_b);

            layers[il] = .{
                .attn_norm = attn_norm,
                .ffn_norm = ffn_norm,
                .wq = wq,
                .wk = wk,
                .wv = wv,
                .wo = wo,
                .w1 = w1,
                .w3 = w3,
                .w2 = w2,
            };
        }

        const quant_pool = try QuantPool.init(gpa, io, num_quant_threads);
        errdefer quant_pool.deinit();

        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(pixtral_kernel_image, &jit);
        errdefer module.unload() catch |err| log.warn("pixtral module unload failed: {t}", .{err});

        return .{
            .gpa = gpa,
            .io = io,
            .loader = loader,
            .quant_pool = quant_pool,
            .precision = precision,
            .preproc_opts = image.PreprocessOpts.pixtral(),
            .patch_conv_w = patch_conv_w,
            .ln_pre_w = ln_pre_w,
            .pre_proj_norm_w = pre_proj_norm_w,
            .merge_w = merge_w,
            .w_in = w_in,
            .w_out = w_out,
            .layers = layers,
            .module = module,
            .fn_patch_conv = try module.function("pixtralPatchConv14x14"),
            .fn_rms_norm = try module.function("pixtralRmsNormBatch"),
            .fn_quant_q8 = try module.function("pixtralQuantQ8Batch"),
            .fn_gemm_imma32 = try module.function("pixtralGemmQ8Imma32"),
            .fn_gemm_imma64 = try module.function("pixtralGemmQ8Imma64"),
            .fn_gemm_tf32 = try module.function("pixtralGemmQ8Tf32"),
            .fn_rope_2d = try module.function("pixtralRope2d"),
            .fn_flash_attn = try module.function("pixtralFlashAttn"),
            .fn_swiglu = try module.function("pixtralSwigluBatch"),
            .fn_add = try module.function("pixtralAddBatch"),
            .fn_unfold = try module.function("pixtralPatchMerge2x2Unfold"),
        };
    }

    /// Unloads the CUDA module, stops the quantization thread pool, and unmaps shards.
    pub fn deinit(self: *PixtralEncoder) void {
        self.module.unload() catch |err| log.warn("pixtral module unload failed: {t}", .{err});
        self.quant_pool.deinit();
        self.loader.deinit();
        self.* = undefined;
    }

    /// Returns currently leased GPU VRAM bytes (`0` at rest).
    pub fn activeVramBytes(self: *const PixtralEncoder) u64 {
        return self.active_vram_bytes.load(.acquire);
    }

    /// Estimates the exact ephemeral GPU VRAM footprint needed to encode `raw_images`
    /// (for pre-encode `VramArbiter.acquire` headroom planning without touching CUDA).
    pub fn estimateVramBytes(raw_images: []const image.RgbImage, precision: PrecisionMode) u64 {
        if (raw_images.len == 0) return 0;
        const opts = image.PreprocessOpts.pixtral();
        const factor = opts.patch_size * opts.merge_size;
        var max_patches: u32 = 4;
        for (raw_images) |rgb| {
            if (rgb.width == 0 or rgb.height == 0) continue;
            const dims = image.pixtralResizeDims(rgb.width, rgb.height, opts.max_image_size, factor);
            const np = (dims.width / opts.patch_size) * (dims.height / opts.patch_size);
            if (np > max_patches) max_patches = np;
        }
        const sc = ScratchLayout.compute(max_patches, precision);
        return @as(u64, weight_slot_bytes) * 2 + sc.total_bytes;
    }

    /// Safety headroom margin reserved above `total_vram_need` when borrowing VRAM (`#208`).
    pub const vram_safety_margin_bytes: u64 = 128 * 1024 * 1024;

    /// Ensures enough card VRAM for `total_vram_need`, asking `borrow` for `total_vram_need + vram_safety_margin_bytes` (`#208`).
    pub fn acquireVramRoomWithProbe(
        ceiling_bytes: u64,
        total_vram_need: u64,
        borrow: ?VramBorrowHook,
        probe: cuda.transfer.CardVramProbe,
    ) cuda.transfer.CeilingError!bool {
        return cuda.transfer.ensureVramRoomWithProbe(ceiling_bytes, total_vram_need, vram_safety_margin_bytes, borrow, probe);
    }

    /// Ephemerally encodes one or more raw RGB images into `[nx * ny, 3072]` F32
    /// embeddings via double-buffered layer streaming (`~135–300 MiB` peak VRAM,
    /// strictly `0 MiB` VRAM before and after return).
    pub fn encodeBatch(
        self: *PixtralEncoder,
        gpa: Allocator,
        raw_images: []const image.RgbImage,
        compute_stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
    ) Error![]EncodedImage {
        return self.encodeBatchWithCapturesAndProgress(gpa, raw_images, compute_stream, borrow, null, null);
    }

    /// Like `encodeBatch`, reporting per-image progress via `on_progress` (`#188`).
    pub fn encodeBatchWithProgress(
        self: *PixtralEncoder,
        gpa: Allocator,
        raw_images: []const image.RgbImage,
        compute_stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
        on_progress: ?image.VisionProgressHook,
    ) Error![]EncodedImage {
        return self.encodeBatchWithCapturesAndProgress(gpa, raw_images, compute_stream, borrow, null, on_progress);
    }

    /// Same as `encodeBatch`, with optional `captures` populated on image `0` for
    /// intermediate tensor numerical parity verification.
    pub fn encodeBatchWithCaptures(
        self: *PixtralEncoder,
        gpa: Allocator,
        raw_images: []const image.RgbImage,
        compute_stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
        captures: ?CaptureHooks,
    ) Error![]EncodedImage {
        return self.encodeBatchWithCapturesAndProgress(gpa, raw_images, compute_stream, borrow, captures, null);
    }

    fn encodeBatchWithCapturesAndProgress(
        self: *PixtralEncoder,
        gpa: Allocator,
        raw_images: []const image.RgbImage,
        compute_stream: ?cuda.Stream,
        borrow: ?VramBorrowHook,
        captures: ?CaptureHooks,
        on_progress: ?image.VisionProgressHook,
    ) Error![]EncodedImage {
        if (raw_images.len == 0) return &.{};
        const total_imgs: u32 = @intCast(raw_images.len);
        if (on_progress) |cb| cb.report(0, total_imgs, false);
        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;

        // 1. Preprocess every image on CPU so we know exact max activation scratch.
        const preprocs = try gpa.alloc(image.PreprocessedImage, raw_images.len);
        var pre_done: usize = 0;
        defer {
            for (preprocs[0..pre_done]) |*p| p.deinit(gpa);
            gpa.free(preprocs);
        }

        var max_patches: u32 = 0;
        for (raw_images, 0..) |rgb, i| {
            preprocs[i] = try image.preprocessPixtral(gpa, rgb, self.preproc_opts);
            pre_done = i + 1;
            const np = preprocs[i].nTokens() * 4;
            if (np > max_patches) max_patches = np;
        }

        const scratch = ScratchLayout.compute(max_patches, self.precision);
        const total_vram_need: u64 = @as(u64, weight_slot_bytes) * 2 + scratch.total_bytes;

        // 2. Enforce strict total card VRAM ceiling (borrowing headroom via hook if needed, #208).
        const borrowed = try acquireVramRoomWithProbe(self.vram_ceiling_bytes, total_vram_need, borrow, cuda.transfer.live_vram_probe);
        defer if (borrowed) {
            if (borrow) |hook| hook.release(false);
        };

        // 3. Allocate ephemeral GPU arena (`2` weight slots + scratch) + pinned host staging + async copy stream.
        const arena_dev = try cuda.memory.alloc(total_vram_need);
        self.active_vram_bytes.store(total_vram_need, .release);
        self.last_peak_vram_bytes = total_vram_need;
        defer {
            cuda.memory.free(arena_dev) catch |err| log.warn("pixtral arena free failed: {t}", .{err});
            self.active_vram_bytes.store(0, .release);
        }

        const d_slots = [2]DevicePtr{ arena_dev, arena_dev + weight_slot_bytes };
        const d_scratch: DevicePtr = arena_dev + weight_slot_bytes * 2;

        const host_stage = try cuda.memory.allocHost(weight_slot_bytes * 2);
        defer cuda.memory.freeHost(host_stage) catch |err| log.warn("pixtral host_stage free failed: {t}", .{err});
        const h_slots = [2][]u8{
            host_stage[0..weight_slot_bytes],
            host_stage[weight_slot_bytes .. weight_slot_bytes * 2],
        };

        const copy_stream = try cuda.Stream.create(.{ .non_blocking = true });
        defer copy_stream.destroy() catch |err| log.warn("pixtral copy_stream destroy failed: {t}", .{err});

        var ev_h2d: [2]cuda.Event = undefined;
        var ev_comp: [2]cuda.Event = undefined;
        var h2d_n: usize = 0;
        var comp_n: usize = 0;
        defer {
            for (0..comp_n) |i| ev_comp[i].destroy() catch |err| log.warn("pixtral ev_comp destroy failed: {t}", .{err});
            for (0..h2d_n) |i| ev_h2d[i].destroy() catch |err| log.warn("pixtral ev_h2d destroy failed: {t}", .{err});
        }
        for (0..2) |i| {
            ev_h2d[i] = try cuda.Event.create(.{ .disable_timing = true });
            h2d_n = i + 1;
            ev_comp[i] = try cuda.Event.create(.{ .disable_timing = true });
            comp_n = i + 1;
        }

        // 4. Encode every image with double-buffered layer streaming.
        const results = try gpa.alloc(EncodedImage, raw_images.len);
        var res_done: usize = 0;
        errdefer {
            for (results[0..res_done]) |*r| r.deinit(gpa);
            gpa.free(results);
        }

        for (preprocs, 0..) |pre, i| {
            if (on_progress) |cb| cb.report(@intCast(i), total_imgs, false);
            const img_caps: ?CaptureHooks = if (i == 0) captures else null;
            const embd = try self.runOne(
                gpa,
                pre,
                d_slots,
                d_scratch,
                scratch,
                h_slots,
                compute_stream,
                copy_stream,
                &ev_h2d,
                &ev_comp,
                img_caps,
            );
            results[i] = .{
                .nx = pre.nx,
                .ny = pre.ny,
                .d_proj = d_proj,
                .embd = embd,
            };
            res_done = i + 1;
            if (on_progress) |cb| cb.report(@intCast(res_done), total_imgs, false);
        }

        if (compute_stream) |s| try s.synchronize() else try cuda.Context.synchronize();
        try copy_stream.synchronize();

        const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        self.last_encode_ms = @as(f64, @floatFromInt(@max(@as(i96, 1), t1 - t0))) / 1e6;
        log.info(
            "Pixtral encoded {d} image(s) in {d:.1} ms | mode={s} peak_vram={d} MiB (0 MiB at rest)",
            .{ raw_images.len, self.last_encode_ms, @tagName(self.precision), total_vram_need >> 20 },
        );
        return results;
    }

    fn stageLayer(self: *PixtralEncoder, il: usize, dst: []u8) void {
        const l = self.layers[il];
        const an_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, dst[layer_layout.off_attn_norm..][0 .. d_model * 4]));
        const fn_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, dst[layer_layout.off_ffn_norm..][0 .. d_model * 4]));
        weights.safetensors_loader.bf16BytesToF32(l.attn_norm, an_f32);
        weights.safetensors_loader.bf16BytesToF32(l.ffn_norm, fn_f32);

        const q8_2048 = weights.safetensors_loader.q8RowBytes(d_model);
        const q8_6144 = weights.safetensors_loader.q8RowBytes(d_ff);
        const m_2048 = @as(usize, d_model) * q8_2048;
        const m_6144 = @as(usize, d_ff) * q8_2048;
        const m_down = @as(usize, d_model) * q8_6144;

        self.quant_pool.quantizeBf16ToQ80(l.wq, dst[layer_layout.off_wq..][0..m_2048], d_model, d_model);
        self.quant_pool.quantizeBf16ToQ80(l.wk, dst[layer_layout.off_wk..][0..m_2048], d_model, d_model);
        self.quant_pool.quantizeBf16ToQ80(l.wv, dst[layer_layout.off_wv..][0..m_2048], d_model, d_model);
        self.quant_pool.quantizeBf16ToQ80(l.wo, dst[layer_layout.off_wo..][0..m_2048], d_model, d_model);
        self.quant_pool.quantizeBf16ToQ80(l.w1, dst[layer_layout.off_w1..][0..m_6144], d_ff, d_model);
        self.quant_pool.quantizeBf16ToQ80(l.w3, dst[layer_layout.off_w3..][0..m_6144], d_ff, d_model);
        self.quant_pool.quantizeBf16ToQ80(l.w2, dst[layer_layout.off_w2..][0..m_down], d_model, d_ff);
    }

    fn stagePatchConv(self: *PixtralEncoder, dst: []u8) void {
        @memcpy(dst[patch_layout.off_patch_w..][0..self.patch_conv_w.len], self.patch_conv_w);
        const ln_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, dst[patch_layout.off_ln_pre..][0 .. d_model * 4]));
        weights.safetensors_loader.bf16BytesToF32(self.ln_pre_w, ln_f32);
    }

    fn stageProjector(self: *PixtralEncoder, dst: []u8) void {
        const pn_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, dst[proj_layout.off_pre_norm..][0 .. d_model * 4]));
        weights.safetensors_loader.bf16BytesToF32(self.pre_proj_norm_w, pn_f32);

        const merge_b = @as(usize, d_model) * weights.safetensors_loader.q8RowBytes(d_model * 4);
        const w_in_b = @as(usize, d_proj) * weights.safetensors_loader.q8RowBytes(d_model);
        const w_out_b = @as(usize, d_proj) * weights.safetensors_loader.q8RowBytes(d_proj);

        self.quant_pool.quantizeBf16ToQ80(self.merge_w, dst[proj_layout.off_merge_w..][0..merge_b], d_model, d_model * 4);
        self.quant_pool.quantizeBf16ToQ80(self.w_in, dst[proj_layout.off_w_in..][0..w_in_b], d_proj, d_model);
        self.quant_pool.quantizeBf16ToQ80(self.w_out, dst[proj_layout.off_w_out..][0..w_out_b], d_proj, d_proj);
    }

    fn launchGemm(
        self: *const PixtralEncoder,
        w_dev: DevicePtr,
        x_f32: DevicePtr,
        x_q8: DevicePtr,
        x_sc: DevicePtr,
        out_dev: DevicePtr,
        tmp_out: DevicePtr,
        n_rows: u32,
        k_cols: u32,
        n_tok: u32,
        epilogue: u32, // 0 = linear, 1 = geluTanh, 2 = add to out_dev
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        const grid_x = (n_rows + 63) / 64;
        switch (self.precision) {
            .q8_tf32 => {
                try cuda.launch(self.fn_gemm_tf32, .{
                    .grid = .{ .x = grid_x, .y = (n_tok + 63) / 64 },
                    .block = .{ .x = 128 },
                    .stream = stream,
                }, .{ w_dev, x_f32, out_dev, n_rows, k_cols, n_tok, epilogue });
            },
            .q8_imma => {
                const dst = if (epilogue == 2) tmp_out else out_dev;
                const act_mode: u32 = if (epilogue == 1) 1 else 0;
                if (n_tok <= 32) {
                    try cuda.launch(self.fn_gemm_imma32, .{
                        .grid = .{ .x = grid_x, .y = (n_tok + 31) / 32 },
                        .block = .{ .x = 128 },
                        .stream = stream,
                    }, .{ w_dev, x_q8, x_sc, dst, n_rows, k_cols, n_tok, act_mode });
                } else {
                    try cuda.launch(self.fn_gemm_imma64, .{
                        .grid = .{ .x = grid_x, .y = (n_tok + 63) / 64 },
                        .block = .{ .x = 128 },
                        .stream = stream,
                    }, .{ w_dev, x_q8, x_sc, dst, n_rows, k_cols, n_tok, act_mode });
                }
                if (epilogue == 2) {
                    const n_elems = n_tok * n_rows;
                    try cuda.launch(self.fn_add, .{
                        .grid = .{ .x = (n_elems + 255) / 256 },
                        .block = .{ .x = 256 },
                        .stream = stream,
                    }, .{ out_dev, tmp_out, n_elems });
                }
            },
        }
    }

    fn launchQuantIfImma(
        self: *const PixtralEncoder,
        x_f32: DevicePtr,
        x_q8: DevicePtr,
        x_sc: DevicePtr,
        n_elems: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        if (self.precision != .q8_imma) return;
        const n_blocks = n_elems >> 5;
        try cuda.launch(self.fn_quant_q8, .{
            .grid = .{ .x = (n_blocks + 7) / 8 },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ x_f32, x_q8, x_sc, n_blocks });
    }

    fn runOne(
        self: *PixtralEncoder,
        gpa: Allocator,
        pre: image.PreprocessedImage,
        d_slots: [2]DevicePtr,
        d_scratch: DevicePtr,
        sc: ScratchLayout,
        h_slots: [2][]u8,
        compute_stream: ?cuda.Stream,
        copy_stream: cuda.Stream,
        ev_h2d: *[2]cuda.Event,
        ev_comp: *[2]cuda.Event,
        captures: ?CaptureHooks,
    ) Error![]f32 {
        const ph: u32 = pre.ny * spatial_merge_size;
        const pw: u32 = pre.nx * spatial_merge_size;
        const n_patches: u32 = ph * pw;
        const n_tokens: u32 = pre.nTokens();
        const also_q8: u32 = if (self.precision == .q8_imma) 1 else 0;

        const d_chw = d_scratch + sc.off_chw;
        const d_h = d_scratch + sc.off_h;
        const d_x_norm = d_scratch + sc.off_x_norm;
        const d_q = d_scratch + sc.off_q;
        const d_k = d_scratch + sc.off_k;
        const d_v = d_scratch + sc.off_v;
        const d_attn_out = d_scratch + sc.off_attn_out;
        const d_ffn_gate = d_scratch + sc.off_ffn_gate;
        const d_ffn_up = d_scratch + sc.off_ffn_up;
        const d_unfolded = d_scratch + sc.off_unfolded;
        const d_merged = d_scratch + sc.off_merged;
        const d_proj_mid = d_scratch + sc.off_proj_mid;
        const d_proj_out = d_scratch + sc.off_proj_out;
        const d_x_q8 = d_scratch + sc.off_x_q8;
        const d_x_sc = d_scratch + sc.off_x_sc;

        // 1. Upload CHW image + PatchConv/ln_pre into slot 0.
        try cuda.memory.copyHtoD(d_chw, std.mem.sliceAsBytes(pre.chw));
        self.stagePatchConv(h_slots[0]);
        try cuda.memory.copyHtoDAsync(d_slots[0], h_slots[0][0..patch_layout.total_bytes], copy_stream);
        try ev_h2d[0].record(copy_stream);

        // Pre-stage Layer 0 into slot 1 while PatchConv + ln_pre execute!
        self.stageLayer(0, h_slots[1]);
        try cuda.memory.copyHtoDAsync(d_slots[1], h_slots[1][0..layer_layout.total_bytes], copy_stream);
        try ev_h2d[1].record(copy_stream);

        // Compute PatchConv + ln_pre from slot 0.
        if (compute_stream) |cs| try cs.waitEvent(ev_h2d[0]) else try ev_h2d[0].synchronize();
        try cuda.launch(self.fn_patch_conv, .{
            .grid = .{ .x = n_patches },
            .block = .{ .x = 256 },
            .stream = compute_stream,
        }, .{ d_chw, d_slots[0] + patch_layout.off_patch_w, d_x_norm, ph, pw, d_model });
        try cuda.launch(self.fn_rms_norm, .{
            .grid = .{ .x = n_patches },
            .block = .{ .x = 256 },
            .stream = compute_stream,
        }, .{ d_x_norm, d_slots[0] + patch_layout.off_ln_pre, d_h, d_x_q8, d_x_sc, d_model, norm_eps, @as(u32, 0) });

        if (compute_stream) |cs| try ev_comp[0].record(cs) else try cuda.Context.synchronize();

        if (captures) |cap| {
            if (cap.after_patch_conv) |dst| {
                if (compute_stream) |cs| try cs.synchronize() else try cuda.Context.synchronize();
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), d_h);
            }
        }

        // 2. Run all 30 transformer layers with double-buffered overlapped HtoD DMA!
        // Layer `il` lives in slot `(il + 1) & 1` (since Layer 0 was pre-staged in slot 1).
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, head_dim));
        var comp_armed = [2]bool{ compute_stream != null, false };
        var h2d_armed = [2]bool{ true, true };

        for (0..n_layers) |il| {
            const cur_slot = (il + 1) & 1;
            const next_slot = cur_slot ^ 1;
            const d_w = d_slots[cur_slot];

            // Overlap CPU quantization + async HtoD DMA of layer `il + 1` (or projector after L29)
            // into `next_slot` while GPU executes layer `il`!
            if (compute_stream) |cs| try cs.waitEvent(ev_h2d[cur_slot]) else try ev_h2d[cur_slot].synchronize();

            // --- Attention ---
            try cuda.launch(self.fn_rms_norm, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = compute_stream,
            }, .{ d_h, d_w + layer_layout.off_attn_norm, d_x_norm, d_x_q8, d_x_sc, d_model, norm_eps, also_q8 });

            try self.launchGemm(d_w + layer_layout.off_wq, d_x_norm, d_x_q8, d_x_sc, d_q, d_q, d_model, d_model, n_patches, 0, compute_stream);
            try self.launchGemm(d_w + layer_layout.off_wk, d_x_norm, d_x_q8, d_x_sc, d_k, d_k, d_model, d_model, n_patches, 0, compute_stream);
            try self.launchGemm(d_w + layer_layout.off_wv, d_x_norm, d_x_q8, d_x_sc, d_v, d_v, d_model, d_model, n_patches, 0, compute_stream);

            try cuda.launch(self.fn_rope_2d, .{
                .grid = .{ .x = n_patches, .y = n_heads },
                .block = .{ .x = 64 },
                .stream = compute_stream,
            }, .{ d_q, d_k, n_patches, pw });

            try cuda.launch(self.fn_flash_attn, .{
                .grid = .{ .x = (n_patches + 63) / 64, .y = n_heads },
                .block = .{ .x = 128 },
                .stream = compute_stream,
            }, .{ d_q, d_k, d_v, d_attn_out, n_patches, attn_scale });

            try self.launchQuantIfImma(d_attn_out, d_x_q8, d_x_sc, n_patches * d_model, compute_stream);
            try self.launchGemm(d_w + layer_layout.off_wo, d_attn_out, d_x_q8, d_x_sc, d_h, d_x_norm, d_model, d_model, n_patches, 2, compute_stream);

            // --- SwiGLU FFN ---
            try cuda.launch(self.fn_rms_norm, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = compute_stream,
            }, .{ d_h, d_w + layer_layout.off_ffn_norm, d_x_norm, d_x_q8, d_x_sc, d_model, norm_eps, also_q8 });

            try self.launchGemm(d_w + layer_layout.off_w1, d_x_norm, d_x_q8, d_x_sc, d_ffn_gate, d_ffn_gate, d_ff, d_model, n_patches, 0, compute_stream);
            try self.launchGemm(d_w + layer_layout.off_w3, d_x_norm, d_x_q8, d_x_sc, d_ffn_up, d_ffn_up, d_ff, d_model, n_patches, 0, compute_stream);

            const ffn_elems = n_patches * d_ff;
            try cuda.launch(self.fn_swiglu, .{
                .grid = .{ .x = (ffn_elems + 255) / 256 },
                .block = .{ .x = 256 },
                .stream = compute_stream,
            }, .{ d_ffn_gate, d_ffn_up, d_ffn_gate, ffn_elems });

            try self.launchQuantIfImma(d_ffn_gate, d_x_q8, d_x_sc, ffn_elems, compute_stream);
            try self.launchGemm(d_w + layer_layout.off_w2, d_ffn_gate, d_x_q8, d_x_sc, d_h, d_x_norm, d_model, d_ff, n_patches, 2, compute_stream);

            if (compute_stream) |cs| {
                try ev_comp[cur_slot].record(cs);
                comp_armed[cur_slot] = true;
            } else {
                try cuda.Context.synchronize();
            }

            // Stage next layer (or projector on the final layer) into `next_slot` now while
            // layer `il` kernels run asynchronously on `compute_stream`!
            if (h2d_armed[next_slot]) try ev_h2d[next_slot].synchronize();
            if (il + 1 < n_layers) {
                self.stageLayer(il + 1, h_slots[next_slot]);
                if (comp_armed[next_slot]) try copy_stream.waitEvent(ev_comp[next_slot]);
                try cuda.memory.copyHtoDAsync(d_slots[next_slot], h_slots[next_slot][0..layer_layout.total_bytes], copy_stream);
                try ev_h2d[next_slot].record(copy_stream);
                h2d_armed[next_slot] = true;
            } else {
                self.stageProjector(h_slots[next_slot]);
                if (comp_armed[next_slot]) try copy_stream.waitEvent(ev_comp[next_slot]);
                try cuda.memory.copyHtoDAsync(d_slots[next_slot], h_slots[next_slot][0..proj_layout.total_bytes], copy_stream);
                try ev_h2d[next_slot].record(copy_stream);
                h2d_armed[next_slot] = true;
            }

            if (captures) |cap| {
                if (il == 0) {
                    if (cap.after_layer_0) |dst| {
                        if (compute_stream) |cs| try cs.synchronize() else try cuda.Context.synchronize();
                        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), d_h);
                    }
                } else if (il == n_layers - 1) {
                    if (cap.after_layer_29) |dst| {
                        if (compute_stream) |cs| try cs.synchronize() else try cuda.Context.synchronize();
                        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), d_h);
                    }
                }
            }
        }

        // 3. Pre-projector RMSNorm -> 2x2 F.unfold -> PatchMerger -> Adapter (w_in -> gelu_tanh -> w_out).
        const proj_slot = (n_layers + 1) & 1; // slot staged after layer 29
        const d_p = d_slots[proj_slot];
        if (compute_stream) |cs| try cs.waitEvent(ev_h2d[proj_slot]) else try ev_h2d[proj_slot].synchronize();

        try cuda.launch(self.fn_rms_norm, .{
            .grid = .{ .x = n_patches },
            .block = .{ .x = 256 },
            .stream = compute_stream,
        }, .{ d_h, d_p + proj_layout.off_pre_norm, d_x_norm, d_x_q8, d_x_sc, d_model, norm_eps, @as(u32, 0) });

        try cuda.launch(self.fn_unfold, .{
            .grid = .{ .x = n_tokens },
            .block = .{ .x = 256 },
            .stream = compute_stream,
        }, .{ d_x_norm, d_unfolded, pre.nx, pre.ny, d_model });

        try self.launchQuantIfImma(d_unfolded, d_x_q8, d_x_sc, n_tokens * d_model * 4, compute_stream);
        try self.launchGemm(d_p + proj_layout.off_merge_w, d_unfolded, d_x_q8, d_x_sc, d_merged, d_merged, d_model, d_model * 4, n_tokens, 0, compute_stream);

        if (captures) |cap| {
            if (cap.after_merger) |dst| {
                if (compute_stream) |cs| try cs.synchronize() else try cuda.Context.synchronize();
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), d_merged);
            }
        }

        try self.launchQuantIfImma(d_merged, d_x_q8, d_x_sc, n_tokens * d_model, compute_stream);
        try self.launchGemm(d_p + proj_layout.off_w_in, d_merged, d_x_q8, d_x_sc, d_proj_mid, d_proj_mid, d_proj, d_model, n_tokens, 1, compute_stream);

        try self.launchQuantIfImma(d_proj_mid, d_x_q8, d_x_sc, n_tokens * d_proj, compute_stream);
        try self.launchGemm(d_p + proj_layout.off_w_out, d_proj_mid, d_x_q8, d_x_sc, d_proj_out, d_proj_out, d_proj, d_proj, n_tokens, 0, compute_stream);

        if (compute_stream) |cs| try cs.synchronize() else try cuda.Context.synchronize();

        const embd = try gpa.alloc(f32, @as(usize, n_tokens) * d_proj);
        errdefer gpa.free(embd);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(embd), d_proj_out);
        return embd;
    }
};

test "Pixtral layout constants fit cleanly inside a single 56 MiB double-buffered slot" {
    try std.testing.expect(patch_layout.total_bytes < layer_layout.total_bytes);
    try std.testing.expect(proj_layout.total_bytes < layer_layout.total_bytes);
    try std.testing.expect(weight_slot_bytes < 56 * 1024 * 1024);

    // 336x224 -> 384 patches -> 96 merged tokens: ephemeral total VRAM < 160 MiB.
    const sc = ScratchLayout.compute(384, .q8_tf32);
    const total_mib = (weight_slot_bytes * 2 + sc.total_bytes) >> 20;
    try std.testing.expect(total_mib < 160);
}
