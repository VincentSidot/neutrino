//! Ephemeral layer-streamed pure-Zig Vision encoder for **Muse-Glimmer-1.5-30B**
//! (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, `#154`).
//!
//! Architecture (exact parity with `ref_sglang_muse_glimmer.py` + `config.json`):
//! - `v.patch_embd.weight` + `.1` (`F32`, `patch_temporal = 2`, pre-summed for images)
//! - Bilinear `32×32` `v.position_embd.weight` (`F32`) + `v.pre_ln` (`LayerNorm`)
//! - `50` ViT-G/14 layers (`d=1536`, `ffn=8960`, `16` heads × `96` head_dim,
//!   2D NeoX RoPE `theta=10000` with 1-indexed `(w+1, h+1)` coords, `32×32`-patch
//!   window attention on 3/4 layers + full attention on `[3, 7, ..., 47, 49]`,
//!   verbatim GGUF `Q4_1` / `Q8_0` weights on `sm_86` `IMMA.16832` Tensor Cores)
//! - `v.post_ln` (`LayerNorm`) -> `2×2` channel-major `pixel_shuffle` (`6144`)
//! - 3-layer `BF16` projector (`mm.0 [6144->4096] -> GELU -> mm.1 [4096->4096] ->
//!   GELU -> mm.2 [4096->6656]`) -> weightless `perception_emb_norm` (`RMSNorm`).
//!
//! Memory contract:
//! - **0 MiB VRAM at rest**: `open()` only `mmap`s the GGUF file and loads the
//!   compiled NVPTX module (`glimmer_vision_kernel_image`).
//! - During `encodeBatch()`, streams each ViT layer (`~30.3 MiB`) and projector
//!   matrix (`<= 54 MiB`) through a single reusable ephemeral VRAM arena
//!   (`~120–240 MiB` peak) and frees 100% of GPU buffers before returning.

const std = @import("std");
const log = std.log.scoped(.glimmer_vision);
const cuda = @import("cuda");
const weights = @import("weights");
const image = @import("image.zig");
const encoder = @import("encoder.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const GgufHeader = weights.gguf.Header;

const glimmer_vision_kernel_image: [:0]const u8 = @embedFile("glimmer_vision_kernel_image");

/// Hard card-wide VRAM ceiling (`22 GiB`, desktop safety).
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;

/// ViT transformer layer count.
pub const n_layers: u32 = 50;
/// ViT hidden width (`16` heads × `96` head_dim).
pub const d_model: u32 = 1536;
/// ViT MLP intermediate width.
pub const d_ff: u32 = 8960;
/// Attention head count.
pub const n_heads: u32 = 16;
/// Attention head dimension (`d_model / n_heads`).
pub const head_dim: u32 = 96;
/// Patch size in pixels (`14×14`).
pub const patch_size: u32 = 14;
/// Spatial pixel-shuffle merge factor (`2×2` patches -> 1 visual token, stride `28`).
pub const merge_size: u32 = 2;
/// Position embedding grid side (`32×32 = 1024`).
pub const pos_grid_side: u32 = 32;
/// Window size in patches (`32` = `448 px / 14`).
pub const window_patches: u32 = 32;
/// Maximum resized image side (`896 px` = `64` patches -> `32×32 = 1024` tokens).
pub const max_image_side: u32 = 896;
/// Pixel-shuffled input width (`d_model * 4 = 6144`).
pub const shuffled_dim: u32 = d_model * 4;
/// Projector intermediate hidden width (`4096`).
pub const proj_hidden: u32 = 4096;
/// Projected LLM embedding dimension (`Muse-Glimmer hidden_size = 6656`).
pub const d_proj: u32 = 6656;
/// ViT LayerNorm epsilon (`1e-5`).
pub const ln_eps: f32 = 1.0e-5;
/// Weightless `perception_emb_norm` RMSNorm epsilon (`1e-5`).
pub const rms_eps: f32 = 1.0e-5;
/// 2D RoPE base frequency (`10000.0`).
pub const rope_theta: f32 = 10_000.0;
/// Muse-Glimmer `<|patch|>` image placeholder token ID (`config.json:image_token_id`).
pub const image_token_id: u32 = 200_092;

/// Errors returned by `GlimmerVisionEncoder`.
pub const Error = error{
    OutOfMemory,
    OpenFailed,
    MapFailed,
    MissingTensor,
    InvalidTensorShape,
    InvalidTensorFormat,
    VramLimitExceeded,
} || cuda.Error || weights.gguf.ParseFileError || image.Error;

/// Encoded visual embeddings returned by `GlimmerVisionEncoder`.
pub const EncodedImage = encoder.EncodedImage;
/// Optional VRAM lease/borrow hook.
pub const VramBorrowHook = encoder.VramBorrowHook;

const TensorSlice = struct {
    offset: usize,
    nbytes: usize,
};

const LayerTensors = struct {
    ln1_w: TensorSlice,
    ln1_b: TensorSlice,
    ln2_w: TensorSlice,
    ln2_b: TensorSlice,
    q_w: TensorSlice,
    q_b: TensorSlice,
    k_w: TensorSlice,
    k_b: TensorSlice,
    v_w: TensorSlice,
    v_b: TensorSlice,
    out_w: TensorSlice,
    out_b: TensorSlice,
    ffn_up_w: TensorSlice,
    ffn_up_b: TensorSlice,
    ffn_down_w: TensorSlice,
    ffn_down_b: TensorSlice,
};

const Kernels = struct {
    patch_embed_pos: cuda.Function,
    layer_norm_q81: cuda.Function,
    quant_q81: cuda.Function,
    gemm_q41: cuda.Function,
    gemm_q80: cuda.Function,
    gemm_bf16: cuda.Function,
    rope_2d: cuda.Function,
    attn: cuda.Function,
    permute: cuda.Function,
    pixel_shuffle: cuda.Function,
    rms_norm_wl: cuda.Function,

    fn load(mod: cuda.Module) cuda.Error!Kernels {
        return .{
            .patch_embed_pos = try mod.function("glimmerVisPatchEmbedPos"),
            .layer_norm_q81 = try mod.function("glimmerVisLayerNormQ81"),
            .quant_q81 = try mod.function("glimmerVisQuantQ81"),
            .gemm_q41 = try mod.function("glimmerVisGemmQ41Imma64"),
            .gemm_q80 = try mod.function("glimmerVisGemmQ80Imma64"),
            .gemm_bf16 = try mod.function("glimmerVisGemmBf16Tf32"),
            .rope_2d = try mod.function("glimmerVisRope2d"),
            .attn = try mod.function("glimmerVisAttn"),
            .permute = try mod.function("glimmerVisPermute"),
            .pixel_shuffle = try mod.function("glimmerVisPixelShuffle"),
            .rms_norm_wl = try mod.function("glimmerVisRmsNormWeightless"),
        };
    }
};

/// Ephemeral layer-streamed Muse-Glimmer Vision encoder (`0 MiB` VRAM at rest).
pub const GlimmerVisionEncoder = struct {
    gpa: Allocator,
    io: std.Io,
    file_map: []align(std.heap.page_size_min) const u8,
    mod: cuda.Module,
    kernels: Kernels,
    vram_ceiling_bytes: u64,

    // Pre-summed `v.patch_embd.weight + v.patch_embd.weight.1` on host (`3.45 MiB`).
    patch_w_sum: []f32,
    pos_embd: TensorSlice,
    pre_ln_w: TensorSlice,
    pre_ln_b: TensorSlice,
    post_ln_w: TensorSlice,
    post_ln_b: TensorSlice,
    mm0_w: TensorSlice,
    mm1_w: TensorSlice,
    mm2_w: TensorSlice,
    layers: [n_layers]LayerTensors,

    /// Opens and `mmap`s `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` and loads the NVPTX module.
    /// Holds **0 MiB** of GPU VRAM at rest.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        mmproj_path: []const u8,
        vram_ceiling_bytes: u64,
    ) Error!GlimmerVisionEncoder {
        var diag: weights.gguf.Diagnostic = .{};
        var hdr = try parseGgufFile(gpa, io, mmproj_path, &diag);
        defer hdr.deinit();

        const file_map = try mmapReadOnly(io, mmproj_path, @intCast(hdr.file_size));
        errdefer std.posix.munmap(file_map);

        const data_off: usize = @intCast(hdr.data_offset);

        const patch0 = try findTensor(&hdr, data_off, "v.patch_embd.weight", .f32, 14 * 14 * 3 * d_model * 4);
        const patch1 = try findTensor(&hdr, data_off, "v.patch_embd.weight.1", .f32, 14 * 14 * 3 * d_model * 4);
        const pos_embd = try findTensor(&hdr, data_off, "v.position_embd.weight", .f32, 1024 * d_model * 4);
        const pre_ln_w = try findTensor(&hdr, data_off, "v.pre_ln.weight", .f32, d_model * 4);
        const pre_ln_b = try findTensor(&hdr, data_off, "v.pre_ln.bias", .f32, d_model * 4);
        const post_ln_w = try findTensor(&hdr, data_off, "v.post_ln.weight", .f32, d_model * 4);
        const post_ln_b = try findTensor(&hdr, data_off, "v.post_ln.bias", .f32, d_model * 4);
        const mm0_w = try findTensor(&hdr, data_off, "mm.0.weight", .bf16, @as(usize, shuffled_dim) * proj_hidden * 2);
        const mm1_w = try findTensor(&hdr, data_off, "mm.1.weight", .bf16, @as(usize, proj_hidden) * proj_hidden * 2);
        const mm2_w = try findTensor(&hdr, data_off, "mm.2.weight", .bf16, @as(usize, proj_hidden) * d_proj * 2);

        const q41_1536_row: usize = (d_model / 32) * 20;
        const q80_1536_row: usize = (d_model / 32) * 34;
        const q80_8960_row: usize = (d_ff / 32) * 34;

        var layers: [n_layers]LayerTensors = undefined;
        var name_buf: [64]u8 = undefined;
        for (0..n_layers) |l| {
            layers[l] = .{
                .ln1_w = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.ln1.weight", l), .f32, d_model * 4),
                .ln1_b = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.ln1.bias", l), .f32, d_model * 4),
                .ln2_w = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.ln2.weight", l), .f32, d_model * 4),
                .ln2_b = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.ln2.bias", l), .f32, d_model * 4),
                .q_w = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.attn_q.weight", l), .q4_1, d_model * q41_1536_row),
                .q_b = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.attn_q.bias", l), .f32, d_model * 4),
                .k_w = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.attn_k.weight", l), .q4_1, d_model * q41_1536_row),
                .k_b = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.attn_k.bias", l), .f32, d_model * 4),
                .v_w = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.attn_v.weight", l), .q8_0, d_model * q80_1536_row),
                .v_b = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.attn_v.bias", l), .f32, d_model * 4),
                .out_w = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.attn_out.weight", l), .q4_1, d_model * q41_1536_row),
                .out_b = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.attn_out.bias", l), .f32, d_model * 4),
                .ffn_up_w = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.ffn_up.weight", l), .q4_1, d_ff * q41_1536_row),
                .ffn_up_b = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.ffn_up.bias", l), .f32, d_ff * 4),
                .ffn_down_w = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.ffn_down.weight", l), .q8_0, d_model * q80_8960_row),
                .ffn_down_b = try findTensor(&hdr, data_off, fmtName(&name_buf, "v.blk.{d}.ffn_down.bias", l), .f32, d_model * 4),
            };
        }

        // Pre-sum `patch_embd.weight + patch_embd.weight.1` on host (`patch_temporal = 2` for static images).
        const patch_elems: usize = 14 * 14 * 3 * d_model;
        const patch_w_sum = try gpa.alloc(f32, patch_elems);
        errdefer gpa.free(patch_w_sum);
        const p0_bytes = file_map[patch0.offset .. patch0.offset + patch0.nbytes];
        const p1_bytes = file_map[patch1.offset .. patch1.offset + patch1.nbytes];
        for (0..patch_elems) |i| {
            const w0: f32 = @bitCast(std.mem.readInt(u32, p0_bytes[i * 4 ..][0..4], .little));
            const w1: f32 = @bitCast(std.mem.readInt(u32, p1_bytes[i * 4 ..][0..4], .little));
            patch_w_sum[i] = w0 + w1;
        }

        var jit: cuda.Jit = .{};
        var mod = try cuda.Module.loadPtx(glimmer_vision_kernel_image, &jit);
        errdefer mod.unload() catch |err| log.warn("glimmer_vision mod unload failed: {t}", .{err});
        const kernels = try Kernels.load(mod);

        log.info("Muse-Glimmer Vision ready: 50L ViT-G/14 + 3L BF16 projector (0 MiB VRAM at rest)", .{});
        return .{
            .gpa = gpa,
            .io = io,
            .file_map = file_map,
            .mod = mod,
            .kernels = kernels,
            .vram_ceiling_bytes = if (vram_ceiling_bytes > 0) vram_ceiling_bytes else default_vram_ceiling_bytes,
            .patch_w_sum = patch_w_sum,
            .pos_embd = pos_embd,
            .pre_ln_w = pre_ln_w,
            .pre_ln_b = pre_ln_b,
            .post_ln_w = post_ln_w,
            .post_ln_b = post_ln_b,
            .mm0_w = mm0_w,
            .mm1_w = mm1_w,
            .mm2_w = mm2_w,
            .layers = layers,
        };
    }

    /// Releases `mmap`, host patch weights, and NVPTX module.
    pub fn deinit(self: *GlimmerVisionEncoder) void {
        self.mod.unload() catch |err| log.warn("glimmer_vision mod unload failed: {t}", .{err});
        self.gpa.free(self.patch_w_sum);
        std.posix.munmap(self.file_map);
        self.* = undefined;
    }

    /// Conservative peak ephemeral VRAM estimate for `VramArbiter.acquire(.vision, ...)`.
    pub fn estimateVramBytes(images: []const image.RgbImage) u64 {
        var max_patches: u64 = 1024;
        for (images) |img| {
            const dims = computeAlignedDims(img.width, img.height);
            const np: u64 = @as(u64, dims.pw) * dims.ph;
            if (np > max_patches) max_patches = np;
        }
        // ~60 MiB reusable weights + activations (~60 KiB/patch) + 32 MiB margin.
        return (96 << 20) + max_patches * (64 << 10);
    }

    /// Ephemerally encodes `images` into `[nx * ny, 6656]` FP32 normalized visual embeddings.
    /// Frees 100% of temporary GPU VRAM before returning (`0 MiB` at rest).
    pub fn encodeBatch(
        self: *GlimmerVisionEncoder,
        gpa: Allocator,
        images: []const image.RgbImage,
        stream_opt: ?cuda.Stream,
        borrow: ?VramBorrowHook,
    ) Error![]EncodedImage {
        return self.encodeBatchWithProgress(gpa, images, stream_opt, borrow, null);
    }

    /// Like `encodeBatch`, reporting per-image progress via `on_progress` (`#188`).
    pub fn encodeBatchWithProgress(
        self: *GlimmerVisionEncoder,
        gpa: Allocator,
        images: []const image.RgbImage,
        stream_opt: ?cuda.Stream,
        _: ?VramBorrowHook,
        on_progress: ?image.VisionProgressHook,
    ) Error![]EncodedImage {
        if (images.len == 0) return &.{};
        const total_imgs: u32 = @intCast(images.len);
        if (on_progress) |cb| cb.report(0, total_imgs, false);
        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const stream = stream_opt orelse try cuda.Stream.create(.{ .non_blocking = true });
        defer if (stream_opt == null) stream.destroy() catch |err| log.warn("glimmer_vision stream destroy failed: {t}", .{err});

        var out = try gpa.alloc(EncodedImage, images.len);
        var built: usize = 0;
        errdefer {
            for (out[0..built]) |*e| e.deinit(gpa);
            gpa.free(out);
        }

        for (images) |img| {
            out[built] = try self.encodeSingle(gpa, img, stream);
            built += 1;
            if (on_progress) |cb| cb.report(@intCast(built), total_imgs, false);
        }

        const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        log.info("Muse-Glimmer Vision encoded {d} image(s) in {d:.1} ms (0 MiB VRAM at rest)", .{
            images.len,
            @as(f64, @floatFromInt(t1 - t0)) / 1.0e6,
        });
        return out;
    }

    fn tensorBytes(self: *const GlimmerVisionEncoder, ts: TensorSlice) []const u8 {
        return self.file_map[ts.offset .. ts.offset + ts.nbytes];
    }

    fn encodeSingle(
        self: *GlimmerVisionEncoder,
        out_gpa: Allocator,
        rgb: image.RgbImage,
        stream: cuda.Stream,
    ) Error!EncodedImage {
        var arena = std.heap.ArenaAllocator.init(self.gpa);
        defer arena.deinit();
        const ra = arena.allocator();

        const dims = computeAlignedDims(rgb.width, rgb.height);
        const h_px: u32 = dims.h_px;
        const w_px: u32 = dims.w_px;
        const ph: u32 = dims.ph;
        const pw: u32 = dims.pw;
        const n_patches: u32 = ph * pw;
        const nx: u32 = pw / merge_size;
        const ny: u32 = ph / merge_size;
        const n_tokens: u32 = nx * ny;

        // 1. Resize + normalize to planar CHW `[-1, 1]` on CPU.
        const pixels = try preprocessImageChw(ra, rgb, h_px, w_px);

        // 2. Precompute bilinear pos lookup, window permutation & ranges, 2D RoPE coords & inv_freq.
        const pos_idx = try ra.alloc(u32, @as(usize, n_patches) * 4);
        const pos_w = try ra.alloc(f32, @as(usize, n_patches) * 4);
        computeBilinearPosLookup(ph, pw, pos_idx, pos_w);

        const win_perm = try ra.alloc(u32, n_patches);
        const inv_perm = try ra.alloc(u32, n_patches);
        const win_start = try ra.alloc(u32, n_patches);
        const win_end = try ra.alloc(u32, n_patches);
        const full_start = try ra.alloc(u32, n_patches);
        const full_end = try ra.alloc(u32, n_patches);
        const rope_w = try ra.alloc(f32, n_patches);
        const rope_h = try ra.alloc(f32, n_patches);
        computeWindowAndRopeMeta(ph, pw, win_perm, inv_perm, win_start, win_end, full_start, full_end, rope_w, rope_h);

        var inv_freq: [24]f32 = undefined;
        for (0..24) |k| {
            const exp_v: f64 = @as(f64, @floatFromInt(2 * k)) / 48.0;
            inv_freq[k] = @floatCast(1.0 / std.math.pow(f64, @as(f64, rope_theta), exp_v));
        }

        // 3. Allocate single ephemeral GPU arena for all activations + reusable weight staging.
        const w_stage_bytes = computeWeightStageBytes();
        const act = computeActLayout(h_px, w_px, n_patches, n_tokens, w_stage_bytes);
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, act.total_bytes);

        const base = try cuda.memory.alloc(act.total_bytes);
        defer cuda.memory.free(base) catch |err| log.warn("glimmer_vision arena free failed: {t}", .{err});

        const d_pixels = base + act.off_pixels;
        const d_pos_idx = base + act.off_pos_idx;
        const d_pos_w = base + act.off_pos_w;
        const d_win_perm = base + act.off_win_perm;
        const d_inv_perm = base + act.off_inv_perm;
        const d_win_start = base + act.off_win_start;
        const d_win_end = base + act.off_win_end;
        const d_full_start = base + act.off_full_start;
        const d_full_end = base + act.off_full_end;
        const d_rope_w = base + act.off_rope_w;
        const d_rope_h = base + act.off_rope_h;
        const d_inv_freq = base + act.off_inv_freq;
        const d_hidden = base + act.off_hidden;
        const d_hidden_alt = base + act.off_hidden_alt;
        const d_q = base + act.off_q;
        const d_k = base + act.off_k;
        const d_v = base + act.off_v;
        const d_mlp = base + act.off_mlp;
        const d_xq8 = base + act.off_xq8;
        const d_xsc = base + act.off_xsc;
        const d_xsum = base + act.off_xsum;
        const d_wstage = base + act.off_wstage;

        // Upload static metadata & pixels.
        try cuda.memory.copyHtoDAsync(d_pixels, std.mem.sliceAsBytes(pixels), stream);
        try cuda.memory.copyHtoDAsync(d_pos_idx, std.mem.sliceAsBytes(pos_idx), stream);
        try cuda.memory.copyHtoDAsync(d_pos_w, std.mem.sliceAsBytes(pos_w), stream);
        try cuda.memory.copyHtoDAsync(d_win_perm, std.mem.sliceAsBytes(win_perm), stream);
        try cuda.memory.copyHtoDAsync(d_inv_perm, std.mem.sliceAsBytes(inv_perm), stream);
        try cuda.memory.copyHtoDAsync(d_win_start, std.mem.sliceAsBytes(win_start), stream);
        try cuda.memory.copyHtoDAsync(d_win_end, std.mem.sliceAsBytes(win_end), stream);
        try cuda.memory.copyHtoDAsync(d_full_start, std.mem.sliceAsBytes(full_start), stream);
        try cuda.memory.copyHtoDAsync(d_full_end, std.mem.sliceAsBytes(full_end), stream);
        try cuda.memory.copyHtoDAsync(d_rope_w, std.mem.sliceAsBytes(rope_w), stream);
        try cuda.memory.copyHtoDAsync(d_rope_h, std.mem.sliceAsBytes(rope_h), stream);
        try cuda.memory.copyHtoDAsync(d_inv_freq, std.mem.sliceAsBytes(&inv_freq), stream);

        // 4. Patch embedding + bilinear pos embedding + `v.pre_ln` + window permutation.
        {
            const d_patch_w = d_wstage;
            const d_pos_tbl = alignUpU64(d_patch_w + self.patch_w_sum.len * 4, 256);
            const d_pre_w = alignUpU64(d_pos_tbl + self.pos_embd.nbytes, 256);
            const d_pre_b = alignUpU64(d_pre_w + self.pre_ln_w.nbytes, 256);

            try cuda.memory.copyHtoDAsync(d_patch_w, std.mem.sliceAsBytes(self.patch_w_sum), stream);
            try cuda.memory.copyHtoDAsync(d_pos_tbl, self.tensorBytes(self.pos_embd), stream);
            try cuda.memory.copyHtoDAsync(d_pre_w, self.tensorBytes(self.pre_ln_w), stream);
            try cuda.memory.copyHtoDAsync(d_pre_b, self.tensorBytes(self.pre_ln_b), stream);

            try cuda.launch(self.kernels.patch_embed_pos, .{
                .grid = .{ .x = divCeil(d_model, 4), .y = n_patches },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{
                d_pixels,
                d_patch_w,
                d_pos_tbl,
                d_pos_idx,
                d_pos_w,
                d_hidden_alt,
                h_px,
                w_px,
                pw,
                d_model,
            });

            try cuda.launch(self.kernels.layer_norm_q81, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{
                d_hidden_alt,
                d_pre_w,
                d_pre_b,
                d_hidden_alt,
                @as(DevicePtr, 0),
                @as(DevicePtr, 0),
                @as(DevicePtr, 0),
                d_model,
                ln_eps,
            });

            // Permute patches into window-contiguous order (`d_hidden_alt -> d_hidden`).
            try cuda.launch(self.kernels.permute, .{
                .grid = .{ .x = divCeil(d_model, 256), .y = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ d_hidden_alt, d_hidden, d_win_perm, d_model });
        }

        // 5. Stream & execute all 50 ViT transformer layers (`~30.3 MiB`/layer).
        const ll = LayerStageLayout.compute();
        const m_grid_64 = divCeil(n_patches, 64);
        const d_grid_64 = divCeil(d_model, 64);
        const ff_grid_64 = divCeil(d_ff, 64);
        const null_ptr: DevicePtr = 0;

        for (0..n_layers) |l| {
            const lt = self.layers[l];
            const d_ln1_w = d_wstage + ll.off_ln1_w;
            const d_ln1_b = d_wstage + ll.off_ln1_b;
            const d_ln2_w = d_wstage + ll.off_ln2_w;
            const d_ln2_b = d_wstage + ll.off_ln2_b;
            const d_qw = d_wstage + ll.off_qw;
            const d_qb = d_wstage + ll.off_qb;
            const d_kw = d_wstage + ll.off_kw;
            const d_kb = d_wstage + ll.off_kb;
            const d_vw = d_wstage + ll.off_vw;
            const d_vb = d_wstage + ll.off_vb;
            const d_ow = d_wstage + ll.off_ow;
            const d_ob = d_wstage + ll.off_ob;
            const d_upw = d_wstage + ll.off_upw;
            const d_upb = d_wstage + ll.off_upb;
            const d_dnw = d_wstage + ll.off_dnw;
            const d_dnb = d_wstage + ll.off_dnb;

            try cuda.memory.copyHtoDAsync(d_ln1_w, self.tensorBytes(lt.ln1_w), stream);
            try cuda.memory.copyHtoDAsync(d_ln1_b, self.tensorBytes(lt.ln1_b), stream);
            try cuda.memory.copyHtoDAsync(d_ln2_w, self.tensorBytes(lt.ln2_w), stream);
            try cuda.memory.copyHtoDAsync(d_ln2_b, self.tensorBytes(lt.ln2_b), stream);
            try cuda.memory.copyHtoDAsync(d_qw, self.tensorBytes(lt.q_w), stream);
            try cuda.memory.copyHtoDAsync(d_qb, self.tensorBytes(lt.q_b), stream);
            try cuda.memory.copyHtoDAsync(d_kw, self.tensorBytes(lt.k_w), stream);
            try cuda.memory.copyHtoDAsync(d_kb, self.tensorBytes(lt.k_b), stream);
            try cuda.memory.copyHtoDAsync(d_vw, self.tensorBytes(lt.v_w), stream);
            try cuda.memory.copyHtoDAsync(d_vb, self.tensorBytes(lt.v_b), stream);
            try cuda.memory.copyHtoDAsync(d_ow, self.tensorBytes(lt.out_w), stream);
            try cuda.memory.copyHtoDAsync(d_ob, self.tensorBytes(lt.out_b), stream);
            try cuda.memory.copyHtoDAsync(d_upw, self.tensorBytes(lt.ffn_up_w), stream);
            try cuda.memory.copyHtoDAsync(d_upb, self.tensorBytes(lt.ffn_up_b), stream);
            try cuda.memory.copyHtoDAsync(d_dnw, self.tensorBytes(lt.ffn_down_w), stream);
            try cuda.memory.copyHtoDAsync(d_dnb, self.tensorBytes(lt.ffn_down_b), stream);

            // 5a. ln1 -> Q8_1
            try cuda.launch(self.kernels.layer_norm_q81, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ d_hidden, d_ln1_w, d_ln1_b, null_ptr, d_xq8, d_xsc, d_xsum, d_model, ln_eps });

            // 5b. Q (Q4_1), K (Q4_1), V (Q8_0)
            try cuda.launch(self.kernels.gemm_q41, .{
                .grid = .{ .x = d_grid_64, .y = m_grid_64 },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{ d_qw, d_qb, d_xq8, d_xsc, d_xsum, d_q, d_model, d_model, n_patches, @as(u32, 0) });
            try cuda.launch(self.kernels.gemm_q41, .{
                .grid = .{ .x = d_grid_64, .y = m_grid_64 },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{ d_kw, d_kb, d_xq8, d_xsc, d_xsum, d_k, d_model, d_model, n_patches, @as(u32, 0) });
            try cuda.launch(self.kernels.gemm_q80, .{
                .grid = .{ .x = d_grid_64, .y = m_grid_64 },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{ d_vw, d_vb, d_xq8, d_xsc, d_v, d_model, d_model, n_patches, @as(u32, 0) });

            // 5c. 2D NeoX RoPE on Q & K + bidirectional Window/Full Attention (`d_hidden_alt` = attn out)
            try cuda.launch(self.kernels.rope_2d, .{
                .grid = .{ .x = n_patches, .y = n_heads },
                .block = .{ .x = 48 },
                .stream = stream,
            }, .{ d_q, d_k, d_rope_w, d_rope_h, d_inv_freq, n_heads });

            const is_full = isFullAttnLayer(@intCast(l));
            try cuda.launch(self.kernels.attn, .{
                .grid = .{ .x = n_patches, .y = n_heads },
                .block = .{ .x = 32 },
                .stream = stream,
            }, .{
                d_q,
                d_k,
                d_v,
                d_hidden_alt,
                if (is_full) d_full_start else d_win_start,
                if (is_full) d_full_end else d_win_end,
                n_heads,
            });

            // 5d. Quantize attn_out -> Q8_1 -> attn_out proj (Q4_1) + residual add into `d_hidden`
            const n_blk_d: u32 = (n_patches * d_model) >> 5;
            try cuda.launch(self.kernels.quant_q81, .{
                .grid = .{ .x = divCeil(n_blk_d, 8) },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ d_hidden_alt, d_xq8, d_xsc, d_xsum, n_blk_d });
            try cuda.launch(self.kernels.gemm_q41, .{
                .grid = .{ .x = d_grid_64, .y = m_grid_64 },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{ d_ow, d_ob, d_xq8, d_xsc, d_xsum, d_hidden, d_model, d_model, n_patches, @as(u32, 2) });

            // 5e. ln2 -> Q8_1 -> ffn_up (Q4_1 + exact GELU) -> Q8_1 -> ffn_down (Q8_0 + residual add)
            try cuda.launch(self.kernels.layer_norm_q81, .{
                .grid = .{ .x = n_patches },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ d_hidden, d_ln2_w, d_ln2_b, null_ptr, d_xq8, d_xsc, d_xsum, d_model, ln_eps });
            try cuda.launch(self.kernels.gemm_q41, .{
                .grid = .{ .x = ff_grid_64, .y = m_grid_64 },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{ d_upw, d_upb, d_xq8, d_xsc, d_xsum, d_mlp, d_ff, d_model, n_patches, @as(u32, 1) });

            const n_blk_ff: u32 = (n_patches * d_ff) >> 5;
            try cuda.launch(self.kernels.quant_q81, .{
                .grid = .{ .x = divCeil(n_blk_ff, 8) },
                .block = .{ .x = 256 },
                .stream = stream,
            }, .{ d_mlp, d_xq8, d_xsc, d_xsum, n_blk_ff });
            try cuda.launch(self.kernels.gemm_q80, .{
                .grid = .{ .x = d_grid_64, .y = m_grid_64 },
                .block = .{ .x = 128 },
                .stream = stream,
            }, .{ d_dnw, d_dnb, d_xq8, d_xsc, d_hidden, d_model, d_ff, n_patches, @as(u32, 2) });
        }

        // 6. Unpermute (`d_hidden -> d_hidden_alt`) -> `v.post_ln` -> `2×2` pixel shuffle (`d_mlp` = `[n_tokens, 6144]`).
        try cuda.launch(self.kernels.permute, .{
            .grid = .{ .x = divCeil(d_model, 256), .y = n_patches },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ d_hidden, d_hidden_alt, d_inv_perm, d_model });

        const d_post_w = d_wstage;
        const d_post_b = alignUpU64(d_post_w + self.post_ln_w.nbytes, 256);
        try cuda.memory.copyHtoDAsync(d_post_w, self.tensorBytes(self.post_ln_w), stream);
        try cuda.memory.copyHtoDAsync(d_post_b, self.tensorBytes(self.post_ln_b), stream);
        try cuda.launch(self.kernels.layer_norm_q81, .{
            .grid = .{ .x = n_patches },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ d_hidden_alt, d_post_w, d_post_b, d_hidden_alt, null_ptr, null_ptr, null_ptr, d_model, ln_eps });

        // Reuse `d_mlp` (`n_patches * 8960 * 4` >= `n_tokens * 6656 * 4`) and `d_q`/`d_k` for projector ping-pong.
        const d_proj_a = d_mlp;
        const d_proj_b = d_hidden; // `n_patches * 1536 * 4` = `n_tokens * 6144 * 4` >= `n_tokens * 4096 * 4`!
        try cuda.launch(self.kernels.pixel_shuffle, .{
            .grid = .{ .x = divCeil(d_model, 256), .y = n_tokens },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ d_hidden_alt, d_proj_a, pw, d_model });

        // 7. Stream 3-layer BF16 projector (`mm.0 -> GELU -> mm.1 -> GELU -> mm.2 -> perception_emb_norm`).
        const t_grid_64 = divCeil(n_tokens, 64);
        // mm.0: `[4096, 6144]` (`d_proj_a -> d_proj_b`)
        try cuda.memory.copyHtoDAsync(d_wstage, self.tensorBytes(self.mm0_w), stream);
        try cuda.launch(self.kernels.gemm_bf16, .{
            .grid = .{ .x = divCeil(proj_hidden, 64), .y = t_grid_64 },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ d_wstage, d_proj_a, d_proj_b, proj_hidden, shuffled_dim, n_tokens, @as(u32, 1) });

        // mm.1: `[4096, 4096]` (`d_proj_b -> d_proj_a`)
        try cuda.memory.copyHtoDAsync(d_wstage, self.tensorBytes(self.mm1_w), stream);
        try cuda.launch(self.kernels.gemm_bf16, .{
            .grid = .{ .x = divCeil(proj_hidden, 64), .y = t_grid_64 },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ d_wstage, d_proj_b, d_proj_a, proj_hidden, proj_hidden, n_tokens, @as(u32, 1) });

        // mm.2: `[6656, 4096]` (`d_proj_a -> d_proj_out` in `d_mlp`? `d_proj_a == d_mlp`, so write to `d_proj_out`!)
        const d_proj_out = base + act.off_proj_out;
        try cuda.memory.copyHtoDAsync(d_wstage, self.tensorBytes(self.mm2_w), stream);
        try cuda.launch(self.kernels.gemm_bf16, .{
            .grid = .{ .x = divCeil(d_proj, 64), .y = t_grid_64 },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ d_wstage, d_proj_a, d_proj_out, d_proj, proj_hidden, n_tokens, @as(u32, 0) });

        // Weightless RMSNorm (`perception_emb_norm`, `eps = 1e-5`)
        try cuda.launch(self.kernels.rms_norm_wl, .{
            .grid = .{ .x = n_tokens },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ d_proj_out, d_proj, rms_eps });

        try stream.synchronize();

        const embd = try out_gpa.alloc(f32, @as(usize, n_tokens) * d_proj);
        errdefer out_gpa.free(embd);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(embd), d_proj_out);

        return .{
            .nx = nx,
            .ny = ny,
            .d_proj = d_proj,
            .embd = embd,
        };
    }
};

// ============================================================================
// Pure-Zig Geometry, Window Permutation, Bilinear Pos Lookup & Preprocessing
// ============================================================================

/// Returns `true` for Muse-Glimmer ViT full-attention layers (`[3, 7, ..., 47, 49]`).
pub fn isFullAttnLayer(layer_idx: u32) bool {
    return (layer_idx % 4 == 3) or (layer_idx == n_layers - 1);
}

const AlignedDims = struct {
    h_px: u32,
    w_px: u32,
    ph: u32,
    pw: u32,
};

/// Computes `(H, W)` aligned to `patch_size * merge_size = 28`, capped at `max_image_side = 896`.
pub fn computeAlignedDims(src_w: u32, src_h: u32) AlignedDims {
    const unit: u32 = patch_size * merge_size; // 28
    const sw: f64 = @floatFromInt(@max(src_w, 1));
    const sh: f64 = @floatFromInt(@max(src_h, 1));
    const max_s: f64 = @floatFromInt(max_image_side);
    const scale: f64 = if (@max(sw, sh) > max_s) max_s / @max(sw, sh) else 1.0;
    const rw: u32 = @intFromFloat(@round(sw * scale / @as(f64, unit)));
    const rh: u32 = @intFromFloat(@round(sh * scale / @as(f64, unit)));
    const uw: u32 = @max(@as(u32, 1), @min(max_image_side / unit, rw));
    const uh: u32 = @max(@as(u32, 1), @min(max_image_side / unit, rh));
    return .{
        .h_px = uh * unit,
        .w_px = uw * unit,
        .ph = uh * merge_size,
        .pw = uw * merge_size,
    };
}

fn preprocessImageChw(ra: Allocator, rgb: image.RgbImage, dst_h: u32, dst_w: u32) Allocator.Error![]f32 {
    const plane: usize = @as(usize, dst_h) * dst_w;
    const out = try ra.alloc(f32, 3 * plane);
    const sw: usize = rgb.width;
    const sh: usize = rgb.height;
    const scale_y: f64 = @as(f64, @floatFromInt(sh)) / @as(f64, @floatFromInt(dst_h));
    const scale_x: f64 = @as(f64, @floatFromInt(sw)) / @as(f64, @floatFromInt(dst_w));

    for (0..dst_h) |y| {
        const sy_f = (@as(f64, @floatFromInt(y)) + 0.5) * scale_y - 0.5;
        const y0_i: isize = @intFromFloat(@floor(sy_f));
        const fy: f32 = @floatCast(sy_f - @as(f64, @floatFromInt(y0_i)));
        const y0: usize = @intCast(std.math.clamp(y0_i, 0, @as(isize, @intCast(sh - 1))));
        const y1: usize = @intCast(std.math.clamp(y0_i + 1, 0, @as(isize, @intCast(sh - 1))));

        for (0..dst_w) |x| {
            const sx_f = (@as(f64, @floatFromInt(x)) + 0.5) * scale_x - 0.5;
            const x0_i: isize = @intFromFloat(@floor(sx_f));
            const fx: f32 = @floatCast(sx_f - @as(f64, @floatFromInt(x0_i)));
            const x0: usize = @intCast(std.math.clamp(x0_i, 0, @as(isize, @intCast(sw - 1))));
            const x1: usize = @intCast(std.math.clamp(x0_i + 1, 0, @as(isize, @intCast(sw - 1))));

            const w00 = (1.0 - fy) * (1.0 - fx);
            const w01 = (1.0 - fy) * fx;
            const w10 = fy * (1.0 - fx);
            const w11 = fy * fx;

            const p00 = (y0 * sw + x0) * 3;
            const p01 = (y0 * sw + x1) * 3;
            const p10 = (y1 * sw + x0) * 3;
            const p11 = (y1 * sw + x1) * 3;

            const dst_idx = y * dst_w + x;
            inline for (0..3) |c| {
                const v: f32 = w00 * @as(f32, @floatFromInt(rgb.pixels[p00 + c])) +
                    w01 * @as(f32, @floatFromInt(rgb.pixels[p01 + c])) +
                    w10 * @as(f32, @floatFromInt(rgb.pixels[p10 + c])) +
                    w11 * @as(f32, @floatFromInt(rgb.pixels[p11 + c]));
                // `mean = 0.5, std = 0.5` -> `(v / 255.0 - 0.5) / 0.5`
                out[c * plane + dst_idx] = v * (1.0 / 127.5) - 1.0;
            }
        }
    }
    return out;
}

/// Exact parity with `muse_glimmer_bilinear_pos_embed_lookup` (`ref_sglang_muse_glimmer.py:432`).
/// Swaps `(ph, pw)` to match `meshgrid(pos_h, pos_w, indexing="xy")` and zero-pads outside `[0, 31]`.
pub fn computeBilinearPosLookup(ph: u32, pw: u32, out_idx: []u32, out_w: []f32) void {
    const side_f: f32 = @floatFromInt(pos_grid_side);
    const side_i: i32 = @intCast(pos_grid_side);
    // Trainer reference sets `h = pw, w = ph` (`meshgrid(indexing="xy")`).
    const h_cnt: u32 = pw;
    const w_cnt: u32 = ph;
    const inv_h: f32 = side_f / @as(f32, @floatFromInt(h_cnt));
    const inv_w: f32 = side_f / @as(f32, @floatFromInt(w_cnt));

    var flat: usize = 0;
    for (0..h_cnt) |hi| {
        const hg: f32 = (@as(f32, @floatFromInt(hi)) + 0.5) * inv_h - 0.5;
        const hf: i32 = @intFromFloat(@floor(hg));
        const hc: i32 = hf + 1;
        const hfrac: f32 = hg - @as(f32, @floatFromInt(hf));
        const hf_ok = hf >= 0 and hf < side_i;
        const hc_ok = hc >= 0 and hc < side_i;
        const hf_c: u32 = @intCast(std.math.clamp(hf, 0, side_i - 1));
        const hc_c: u32 = @intCast(std.math.clamp(hc, 0, side_i - 1));

        for (0..w_cnt) |wi| {
            const wg: f32 = (@as(f32, @floatFromInt(wi)) + 0.5) * inv_w - 0.5;
            const wf: i32 = @intFromFloat(@floor(wg));
            const wc: i32 = wf + 1;
            const wfrac: f32 = wg - @as(f32, @floatFromInt(wf));
            const wf_ok = wf >= 0 and wf < side_i;
            const wc_ok = wc >= 0 and wc < side_i;
            const wf_c: u32 = @intCast(std.math.clamp(wf, 0, side_i - 1));
            const wc_c: u32 = @intCast(std.math.clamp(wc, 0, side_i - 1));

            const base = flat * 4;
            out_idx[base + 0] = hf_c * pos_grid_side + wf_c;
            out_idx[base + 1] = hf_c * pos_grid_side + wc_c;
            out_idx[base + 2] = hc_c * pos_grid_side + wf_c;
            out_idx[base + 3] = hc_c * pos_grid_side + wc_c;

            out_w[base + 0] = if (hf_ok and wf_ok) (1.0 - hfrac) * (1.0 - wfrac) else 0.0;
            out_w[base + 1] = if (hf_ok and wc_ok) (1.0 - hfrac) * wfrac else 0.0;
            out_w[base + 2] = if (hc_ok and wf_ok) hfrac * (1.0 - wfrac) else 0.0;
            out_w[base + 3] = if (hc_ok and wc_ok) hfrac * wfrac else 0.0;
            flat += 1;
        }
    }
}

/// Computes `32×32`-patch window permutation, inverse permutation, per-token attention
/// ranges, and 1-indexed `(w + 1, h + 1)` 2D RoPE coordinates in window-permuted order.
pub fn computeWindowAndRopeMeta(
    ph: u32,
    pw: u32,
    win_perm: []u32,
    inv_perm: []u32,
    win_start: []u32,
    win_end: []u32,
    full_start: []u32,
    full_end: []u32,
    rope_w: []f32,
    rope_h: []f32,
) void {
    const n_patches: u32 = ph * pw;
    const ny_win: u32 = divCeil(ph, window_patches);
    const nx_win: u32 = divCeil(pw, window_patches);

    var cursor: u32 = 0;
    for (0..ny_win) |wy| {
        const y0: u32 = @as(u32, @intCast(wy)) * window_patches;
        const y1: u32 = @min(y0 + window_patches, ph);
        for (0..nx_win) |wx| {
            const x0: u32 = @as(u32, @intCast(wx)) * window_patches;
            const x1: u32 = @min(x0 + window_patches, pw);
            const seg_start = cursor;
            var y = y0;
            while (y < y1) : (y += 1) {
                var x = x0;
                while (x < x1) : (x += 1) {
                    const orig = y * pw + x;
                    win_perm[cursor] = orig;
                    inv_perm[orig] = cursor;
                    rope_w[cursor] = @floatFromInt(x + 1);
                    rope_h[cursor] = @floatFromInt(y + 1);
                    cursor += 1;
                }
            }
            const seg_end = cursor;
            for (seg_start..seg_end) |idx| {
                win_start[idx] = seg_start;
                win_end[idx] = seg_end;
                full_start[idx] = 0;
                full_end[idx] = n_patches;
            }
        }
    }
}

// ============================================================================
// Ephemeral Arena Layouts & GGUF Helpers
// ============================================================================

const LayerStageLayout = struct {
    off_ln1_w: u64,
    off_ln1_b: u64,
    off_ln2_w: u64,
    off_ln2_b: u64,
    off_qw: u64,
    off_qb: u64,
    off_kw: u64,
    off_kb: u64,
    off_vw: u64,
    off_vb: u64,
    off_ow: u64,
    off_ob: u64,
    off_upw: u64,
    off_upb: u64,
    off_dnw: u64,
    off_dnb: u64,
    total_bytes: u64,

    fn compute() LayerStageLayout {
        var cur: u64 = 0;
        const f32_d: u64 = d_model * 4;
        const f32_ff: u64 = d_ff * 4;
        const q41_dd: u64 = @as(u64, d_model) * (d_model / 32) * 20;
        const q80_dd: u64 = @as(u64, d_model) * (d_model / 32) * 34;
        const q41_ffd: u64 = @as(u64, d_ff) * (d_model / 32) * 20;
        const q80_dff: u64 = @as(u64, d_model) * (d_ff / 32) * 34;

        const off_ln1_w = take(&cur, f32_d);
        const off_ln1_b = take(&cur, f32_d);
        const off_ln2_w = take(&cur, f32_d);
        const off_ln2_b = take(&cur, f32_d);
        const off_qw = take(&cur, q41_dd);
        const off_qb = take(&cur, f32_d);
        const off_kw = take(&cur, q41_dd);
        const off_kb = take(&cur, f32_d);
        const off_vw = take(&cur, q80_dd);
        const off_vb = take(&cur, f32_d);
        const off_ow = take(&cur, q41_dd);
        const off_ob = take(&cur, f32_d);
        const off_upw = take(&cur, q41_ffd);
        const off_upb = take(&cur, f32_ff);
        const off_dnw = take(&cur, q80_dff);
        const off_dnb = take(&cur, f32_d);

        return .{
            .off_ln1_w = off_ln1_w,
            .off_ln1_b = off_ln1_b,
            .off_ln2_w = off_ln2_w,
            .off_ln2_b = off_ln2_b,
            .off_qw = off_qw,
            .off_qb = off_qb,
            .off_kw = off_kw,
            .off_kb = off_kb,
            .off_vw = off_vw,
            .off_vb = off_vb,
            .off_ow = off_ow,
            .off_ob = off_ob,
            .off_upw = off_upw,
            .off_upb = off_upb,
            .off_dnw = off_dnw,
            .off_dnb = off_dnb,
            .total_bytes = alignUpU64(cur, 256),
        };
    }
};

fn computeWeightStageBytes() u64 {
    const layer_b = LayerStageLayout.compute().total_bytes;
    const mm0_b: u64 = @as(u64, shuffled_dim) * proj_hidden * 2;
    const mm2_b: u64 = @as(u64, proj_hidden) * d_proj * 2;
    const patch_pos_b: u64 = alignUpU64(14 * 14 * 3 * d_model * 4, 256) + alignUpU64(1024 * d_model * 4, 256) + 32_768;
    return alignUpU64(@max(@max(layer_b, mm0_b), @max(mm2_b, patch_pos_b)), 256);
}

const ActLayout = struct {
    off_pixels: u64,
    off_pos_idx: u64,
    off_pos_w: u64,
    off_win_perm: u64,
    off_inv_perm: u64,
    off_win_start: u64,
    off_win_end: u64,
    off_full_start: u64,
    off_full_end: u64,
    off_rope_w: u64,
    off_rope_h: u64,
    off_inv_freq: u64,
    off_hidden: u64,
    off_hidden_alt: u64,
    off_q: u64,
    off_k: u64,
    off_v: u64,
    off_mlp: u64,
    off_proj_out: u64,
    off_xq8: u64,
    off_xsc: u64,
    off_xsum: u64,
    off_wstage: u64,
    total_bytes: u64,
};

fn computeActLayout(h_px: u32, w_px: u32, n_patches: u32, n_tokens: u32, w_stage_bytes: u64) ActLayout {
    var cur: u64 = 0;
    const np: u64 = n_patches;
    const nt: u64 = n_tokens;
    const off_pixels = take(&cur, 3 * @as(u64, h_px) * w_px * 4);
    const off_pos_idx = take(&cur, np * 4 * 4);
    const off_pos_w = take(&cur, np * 4 * 4);
    const off_win_perm = take(&cur, np * 4);
    const off_inv_perm = take(&cur, np * 4);
    const off_win_start = take(&cur, np * 4);
    const off_win_end = take(&cur, np * 4);
    const off_full_start = take(&cur, np * 4);
    const off_full_end = take(&cur, np * 4);
    const off_rope_w = take(&cur, np * 4);
    const off_rope_h = take(&cur, np * 4);
    const off_inv_freq = take(&cur, 24 * 4);

    const hidden_bytes = @max(np * d_model * 4, nt * proj_hidden * 4);
    const off_hidden = take(&cur, hidden_bytes);
    const off_hidden_alt = take(&cur, np * d_model * 4);
    const off_q = take(&cur, np * d_model * 4);
    const off_k = take(&cur, np * d_model * 4);
    const off_v = take(&cur, np * d_model * 4);
    const off_mlp = take(&cur, @max(np * d_ff * 4, nt * shuffled_dim * 4));
    const off_proj_out = take(&cur, nt * d_proj * 4);
    const off_xq8 = take(&cur, np * d_ff);
    const off_xsc = take(&cur, np * (d_ff >> 5) * 4);
    const off_xsum = take(&cur, np * (d_ff >> 5) * 4);
    const off_wstage = take(&cur, w_stage_bytes);

    return .{
        .off_pixels = off_pixels,
        .off_pos_idx = off_pos_idx,
        .off_pos_w = off_pos_w,
        .off_win_perm = off_win_perm,
        .off_inv_perm = off_inv_perm,
        .off_win_start = off_win_start,
        .off_win_end = off_win_end,
        .off_full_start = off_full_start,
        .off_full_end = off_full_end,
        .off_rope_w = off_rope_w,
        .off_rope_h = off_rope_h,
        .off_inv_freq = off_inv_freq,
        .off_hidden = off_hidden,
        .off_hidden_alt = off_hidden_alt,
        .off_q = off_q,
        .off_k = off_k,
        .off_v = off_v,
        .off_mlp = off_mlp,
        .off_proj_out = off_proj_out,
        .off_xq8 = off_xq8,
        .off_xsc = off_xsc,
        .off_xsum = off_xsum,
        .off_wstage = off_wstage,
        .total_bytes = alignUpU64(cur, 256),
    };
}

fn take(cur: *u64, nbytes: u64) u64 {
    const off = alignUpU64(cur.*, 256);
    cur.* = off + nbytes;
    return off;
}

fn alignUpU64(v: u64, a: u64) u64 {
    return std.mem.alignForward(u64, v, a);
}

fn divCeil(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

fn fmtName(buf: *[64]u8, comptime fmt: []const u8, l: usize) []const u8 {
    return std.mem.print(buf, fmt, .{l}) catch "";
}

const ExpectedGgml = enum(u32) {
    f32 = 0,
    q4_1 = 3,
    q8_0 = 8,
    bf16 = 30,
};

fn findTensor(
    hdr: *const GgufHeader,
    data_off: usize,
    name: []const u8,
    expected_fmt: ExpectedGgml,
    expected_bytes: usize,
) Error!TensorSlice {
    const info = hdr.findTensor(name) orelse return error.MissingTensor;
    if (weights.gguf.ggmlTypeOf(info.format) != @backingInt(expected_fmt)) return error.InvalidTensorFormat;
    const nbytes: usize = @intCast(info.bytes);
    if (nbytes != expected_bytes) return error.InvalidTensorShape;
    return .{
        .offset = data_off + @as(usize, @intCast(info.offset)),
        .nbytes = nbytes,
    };
}

fn parseGgufFile(gpa: Allocator, io: std.Io, path: []const u8, diag: *weights.gguf.Diagnostic) Error!GgufHeader {
    return try weights.gguf.parseFile(gpa, io, std.Io.Dir.cwd(), path, diag);
}

fn mmapReadOnly(io: std.Io, path: []const u8, len: usize) Error![]align(std.heap.page_size_min) const u8 {
    return weights.mmap.mapFileReadOnly(io, path, len, .private) catch |err| return switch (err) {
        error.OpenFailed => error.OpenFailed,
        else => error.MapFailed,
    };
}

// ============================================================================
// Unit Tests (Host-Only, Zero CUDA)
// ============================================================================

test "Muse-Glimmer Vision geometry, full-attn schedule, and bilinear lookup invariants" {
    const d1 = computeAlignedDims(1024, 512);
    try std.testing.expectEqual(@as(u32, 896), d1.w_px);
    try std.testing.expectEqual(@as(u32, 448), d1.h_px);
    try std.testing.expectEqual(@as(u32, 64), d1.pw);
    try std.testing.expectEqual(@as(u32, 32), d1.ph);

    try std.testing.expect(!isFullAttnLayer(0));
    try std.testing.expect(isFullAttnLayer(3));
    try std.testing.expect(isFullAttnLayer(47));
    try std.testing.expect(!isFullAttnLayer(48));
    try std.testing.expect(isFullAttnLayer(49));

    // Identity bilinear lookup on a 32x32 patch grid: exact weight 1.0 on each cell!
    var idxs: [32 * 32 * 4]u32 = undefined;
    var wts: [32 * 32 * 4]f32 = undefined;
    computeBilinearPosLookup(32, 32, &idxs, &wts);
    for (0..1024) |i| {
        const sum = wts[i * 4 + 0] + wts[i * 4 + 1] + wts[i * 4 + 2] + wts[i * 4 + 3];
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-6);
        try std.testing.expectEqual(@as(u32, @intCast(i)), idxs[i * 4 + 0]);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), wts[i * 4 + 0], 1e-6);
    }

    // Window permutation & inverse permutation round-trip on 64x32 grid (2 windows of 32x32).
    const np: usize = 32 * 64;
    var wp: [np]u32 = undefined;
    var ip: [np]u32 = undefined;
    var ws: [np]u32 = undefined;
    var we: [np]u32 = undefined;
    var fs: [np]u32 = undefined;
    var fe: [np]u32 = undefined;
    var rw: [np]f32 = undefined;
    var rh: [np]f32 = undefined;
    computeWindowAndRopeMeta(32, 64, &wp, &ip, &ws, &we, &fs, &fe, &rw, &rh);
    for (0..np) |i| {
        try std.testing.expectEqual(@as(u32, @intCast(i)), ip[wp[i]]);
        try std.testing.expectEqual(@as(u32, 0), fs[i]);
        try std.testing.expectEqual(@as(u32, np), fe[i]);
        try std.testing.expect(we[i] - ws[i] == 1024);
    }
}
