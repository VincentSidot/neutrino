//! Ephemeral pure-Zig GPU image generation & editing module (`#83`).
//!
//! Designed around generic `comptime`-friendly DiT primitives shared across
//! `int8_convrot` models (`Qwen-Image-2.1`, `Ideogram 4.6`, shared `Qwen3-VL 8B`):
//! - `convrot256`: radix-4 `H_256 = (1/16) * H_4^{otimes 4}` orthogonal rotation
//!   matching ComfyUI `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`.
//! - `convrotGemmInt8Imma`: `IMMA.16832` (`142 TOPS` on `sm_86`) GEMM with fused
//!   gated-residual epilogue.
//! - `flashAttnInt8Imma128`: pure INT8 Tensor Core FlashAttention (`Q@K^T` and `P@V`
//!   both on `IMMA.16832`) with SmoothK and causal/block-causal masking.

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const weights = @import("weights");

/// Ephemeral `Qwen-Image-2.1` RGB/RGBA 2D VAE (decoder + encoder, `0 MiB` at rest).
pub const vae = @import("vae.zig");
/// Shared VAE banding, 2D tiling, feather blending, and stage weight streaming (`#179`).
pub const vae_tile = @import("vae_tile.zig");
/// See `vae.QwenImage21Vae`.
pub const QwenImage21Vae = vae.QwenImage21Vae;
/// Ephemeral `Flux.2` / `Ideogram 4.6` 32-channel `AutoencoderKL` VAE (`0 MiB` at rest).
pub const flux2_vae = @import("flux2_vae.zig");
/// See `flux2_vae.Flux2Vae`.
pub const Flux2Vae = flux2_vae.Flux2Vae;
/// Ephemeral `Qwen-Image-2.1` 32L Single-Stream DiT (`0 MiB` at rest, Prefix KV Cache).
pub const qwen_image21 = @import("qwen_image21.zig");
/// See `qwen_image21.QwenImage21Dit`.
pub const QwenImage21Dit = qwen_image21.QwenImage21Dit;
/// Ephemeral ConvRot-space BF16 DiT LoRA & LoKr loader (`Qwen-Image-2.1` & `Ideogram 4.6`, `0 MiB` at rest, `#186`).
pub const lora = @import("lora.zig");
/// Shared multi-architecture LoRA + LoKr key parser and Kronecker packer (`#186`).
pub const lora_lokr = @import("lora_lokr.zig");
/// Ephemeral `Ideogram 4.6` 34L Single-Stream DiT (`0 MiB` at rest, T2I + multi-ref Edit).
pub const ideogram46 = @import("ideogram46.zig");
/// See `ideogram46.Ideogram46Dit`.
pub const Ideogram46Dit = ideogram46.Ideogram46Dit;
/// Shared ephemeral `Qwen3-VL 8B int8_convrot` condition encoder (`Qwen-Image-2.1` & `Ideogram 4.6`).
pub const qwen3vl = @import("qwen3vl.zig");
/// See `qwen3vl.Qwen3VlEncoder`.
pub const Qwen3VlEncoder = qwen3vl.Qwen3VlEncoder;
/// Minimal pure-Zig PNG encoder (`RGB` and `RGBA`, zero external dependencies).
pub const png = @import("png.zig");
/// Training-free TaylorSeer feature forecasting for Flow-Matching DiTs (`#95`).
pub const taylorseer = @import("taylorseer.zig");
/// Training-free DiCache shallow-layer online probe adaptive caching for Flow-Matching DiTs (`#96`).
pub const dicache = @import("dicache.zig");
/// Per-step observer hook, stage lifecycle events, and cancel helpers (`#170`).
pub const events = @import("events.zig");
/// Region-limited image editing helpers (latent blending & feathered compositing, `#172`).
pub const region = @import("region.zig");
/// See `region.Region`.
pub const Region = region.Region;
/// Live denoise `x0` preview decoding (Pass 1 fitted linear maps & slow-client frame dropping, `#171`).
pub const preview = @import("preview.zig");
/// See `preview.Mode`.
pub const PreviewMode = preview.Mode;
/// Official per-model noise schedules, `denoise` starting-sigma curves, and native size presets (`#177`).
pub const schedule = @import("schedule.zig");
/// Per-stage VRAM pre-flight planning, decode retry, and live `max_pixels_now` (`#178`).
pub const vram_plan = @import("vram_plan.zig");
/// See `events.Stage`.
pub const Stage = events.Stage;
/// See `events.Part`.
pub const Part = events.Part;
/// See `events.Unit`.
pub const Unit = events.Unit;
/// See `events.StageProgress`.
pub const StageProgress = events.StageProgress;
/// See `events.StepEvent`.
pub const StepEvent = events.StepEvent;
/// See `events.StepObserver`.
pub const StepObserver = events.StepObserver;
/// High-level ephemeral T2I + multi-ref Edit pipelines (`QwenImage21Pipeline`, `Ideogram46Pipeline`, `AutoPipeline`).
pub const pipeline = @import("pipeline.zig");
/// See `pipeline.ImageGenBackend`.
pub const ImageGenBackend = pipeline.ImageGenBackend;
/// See `pipeline.QwenImage21Pipeline`.
pub const QwenImage21Pipeline = pipeline.QwenImage21Pipeline;
/// See `pipeline.Ideogram46Pipeline`.
pub const Ideogram46Pipeline = pipeline.Ideogram46Pipeline;
/// See `pipeline.AutoPipeline`.
pub const AutoPipeline = pipeline.AutoPipeline;

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;

/// Device byte offsets of one `int8_convrot` linear layer (`weight` + per-row `weight_scale`).
pub const LinearI8Offsets = struct {
    w_q: u64,
    w_s: u64,
};

/// Errors returned by `SpanLayoutBuilder`.
pub const SpanLayoutError = error{
    ShapeMismatch,
    NameTooLong,
    OutOfMemory,
} || weights.safetensors.Error;

/// Builds a 256-byte-aligned contiguous GPU weight arena layout (`FileSpan` list)
/// from a `SafetensorsFile` (shared across `Qwen3VlEncoder`, `QwenImage21Dit`, `Ideogram46Dit`).
pub const SpanLayoutBuilder = struct {
    sf: *const SafetensorsFile,
    gpa: Allocator,
    ops: std.ArrayList(cuda.transfer.FileSpan) = .empty,
    cur: u64 = 0,

    /// Releases the internal span list if not transferred via `toOwnedSlice`.
    pub fn deinit(self: *SpanLayoutBuilder) void {
        self.ops.deinit(self.gpa);
    }

    /// Appends tensor `name` at the next 256-byte boundary and returns its device offset.
    pub fn addTensor(self: *SpanLayoutBuilder, name: []const u8) SpanLayoutError!u64 {
        const info = try self.sf.get(name);
        const off = alignUp(self.cur, 256);
        self.cur = alignUp(off + info.byte_len, 256);
        try self.ops.append(self.gpa, .{
            .file_off = self.sf.data_offset + info.offset,
            .dev_off = off,
            .n_bytes = info.byte_len,
        });
        return off;
    }

    /// Appends tensor `name` after validating `expected_dtype` and `expected_bytes`.
    pub fn addRaw(
        self: *SpanLayoutBuilder,
        name: []const u8,
        expected_dtype: weights.safetensors.DType,
        expected_bytes: u64,
    ) SpanLayoutError!u64 {
        const info = try self.sf.get(name);
        if (info.dtype != expected_dtype or info.byte_len != expected_bytes) return error.ShapeMismatch;
        const off = alignUp(self.cur, 256);
        self.cur = alignUp(off + info.byte_len, 256);
        try self.ops.append(self.gpa, .{
            .file_off = self.sf.data_offset + info.offset,
            .dev_off = off,
            .n_bytes = info.byte_len,
        });
        return off;
    }

    /// Appends `{prefix}.weight` and `{prefix}.weight_scale` without shape checks.
    pub fn addLinearI8(self: *SpanLayoutBuilder, prefix: []const u8) SpanLayoutError!LinearI8Offsets {
        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        const wn = std.mem.print(&b0, "{s}.weight", .{prefix}) catch return error.NameTooLong;
        const sn = std.mem.print(&b1, "{s}.weight_scale", .{prefix}) catch return error.NameTooLong;
        return .{
            .w_q = try self.addTensor(wn),
            .w_s = try self.addTensor(sn),
        };
    }

    /// Appends `{prefix}.weight` (`i8`, `m_cols * k_dim`) and `{prefix}.weight_scale` (`f32`, `m_cols * 4`).
    pub fn addLinearI8Checked(self: *SpanLayoutBuilder, prefix: []const u8, m_cols: u64, k_dim: u64) SpanLayoutError!LinearI8Offsets {
        var b0: [128]u8 = undefined;
        var b1: [128]u8 = undefined;
        const wn = std.mem.print(&b0, "{s}.weight", .{prefix}) catch return error.NameTooLong;
        const sn = std.mem.print(&b1, "{s}.weight_scale", .{prefix}) catch return error.NameTooLong;
        return .{
            .w_q = try self.addRaw(wn, .i8, m_cols * k_dim),
            .w_s = try self.addRaw(sn, .f32, m_cols * @sizeOf(f32)),
        };
    }

    /// Transfers ownership of the accumulated `FileSpan` slice to the caller.
    pub fn toOwnedSlice(self: *SpanLayoutBuilder) Allocator.Error![]cuda.transfer.FileSpan {
        return self.ops.toOwnedSlice(self.gpa);
    }
};

/// ConvRot orthogonal rotation group size (`256 = 4^4`).
pub const convrot_group_size: usize = 256;

/// Compiled GPU kernel handles for `src/image_gen/kernels.zig`.
pub const KernelFns = struct {
    module: cuda.Module,
    convrot256_quant_i8: cuda.Function,
    convrot_gemm_int8: cuda.Function,
    fa_k_mean_128: cuda.Function,
    fa_quant_q_128: cuda.Function,
    fa_quant_k_128: cuda.Function,
    fa_quant_v_128: cuda.Function,
    fa_int8_imma_128: cuda.Function,
    vae_rms_norm_silu: cuda.Function,
    vae_conv2d_hmma: cuda.Function,
    vae_upsample_2x: cuda.Function,
    vae_dup_up_add: cuda.Function,
    vae_avg_down_add: cuda.Function,
    vae_mid_attn: cuda.Function,
    dit_mod_ln_convrot: cuda.Function,
    dit_swiglu_convrot: cuda.Function,
    dit_rms_rope_3d: cuda.Function,
    dit_bf16_gemm: cuda.Function,
    dit_lora_down: cuda.Function,
    dit_lora_up_add: cuda.Function,
    dit_dequant_inv_convrot: cuda.Function,
    dit_lokr_contract_add: cuda.Function,
    dit_zc_rms_norm: cuda.Function,
    dit_last_ln: cuda.Function,
    dit_cast_bf16: cuda.Function,
    llm_rms_convrot: cuda.Function,
    llm_swiglu_sep_convrot: cuda.Function,
    llm_rms_rope_half: cuda.Function,
    llm_causal_attn_gqa: cuda.Function,
    vae_gn32_stats: cuda.Function,
    vae_gn32_silu: cuda.Function,
    dit_rms_scale_convrot: cuda.Function,
    dit_rms_gate_res_add: cuda.Function,
    dit_rms_norm_f32: cuda.Function,
    dit_qkv_rms_rope_256: cuda.Function,
    fa_k_mean_256: cuda.Function,
    fa_quant_q_256: cuda.Function,
    fa_quant_k_256: cuda.Function,
    fa_quant_v_256: cuda.Function,
    fa_int8_imma_256: cuda.Function,
    dit_add_bias_f32: cuda.Function,
    dit_adaln_split4: cuda.Function,

    /// Load compiled `image_gen` NVPTX/CUBIN module (0 MiB weight VRAM).
    pub fn load(kernel_image: [:0]const u8) cuda.Error!KernelFns {
        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernel_image, &jit);
        errdefer module.unload() catch |err| log.warn("image_gen module unload failed on errdefer: {t}", .{err});
        return .{
            .module = module,
            .convrot256_quant_i8 = try module.function("convrot256QuantI8"),
            .convrot_gemm_int8 = try module.function("convrotGemmInt8Imma"),
            .fa_k_mean_128 = try module.function("flashAttnKMean128"),
            .fa_quant_q_128 = try module.function("flashAttnQuantQ128"),
            .fa_quant_k_128 = try module.function("flashAttnQuantK128"),
            .fa_quant_v_128 = try module.function("flashAttnQuantV128"),
            .fa_int8_imma_128 = try module.function("flashAttnInt8Imma128"),
            .vae_rms_norm_silu = try module.function("vaeRmsNormSilu"),
            .vae_conv2d_hmma = try module.function("vaeConv2dHmma"),
            .vae_upsample_2x = try module.function("vaeUpsample2xNearest"),
            .vae_dup_up_add = try module.function("vaeDupUpShortcutAdd"),
            .vae_avg_down_add = try module.function("vaeAvgDownShortcutAdd"),
            .vae_mid_attn = try module.function("vaeMidAttn1Head"),
            .dit_mod_ln_convrot = try module.function("ditModLnConvrot256QuantI8"),
            .dit_swiglu_convrot = try module.function("ditSwigluConvrot256QuantI8"),
            .dit_rms_rope_3d = try module.function("ditRmsNormRope3d"),
            .dit_bf16_gemm = try module.function("ditBf16Gemm"),
            .dit_lora_down = try module.function("ditLoraDownI8Bf16"),
            .dit_lora_up_add = try module.function("ditLoraUpAddBf16"),
            .dit_dequant_inv_convrot = try module.function("ditDequantInvConvrot256"),
            .dit_lokr_contract_add = try module.function("ditLokrContractAdd"),
            .dit_zc_rms_norm = try module.function("ditZeroCenteredRmsNorm"),
            .dit_last_ln = try module.function("ditLastLayerNorm"),
            .dit_cast_bf16 = try module.function("ditCastBf16"),
            .llm_rms_convrot = try module.function("llmRmsNormConvrot256QuantI8"),
            .llm_swiglu_sep_convrot = try module.function("llmSwigluSepConvrot256QuantI8"),
            .llm_rms_rope_half = try module.function("llmRmsNormRopeSplitHalf"),
            .llm_causal_attn_gqa = try module.function("llmCausalAttnF32Gqa"),
            .vae_gn32_stats = try module.function("vaeGroupNorm32Stats"),
            .vae_gn32_silu = try module.function("vaeGroupNorm32Silu"),
            .dit_rms_scale_convrot = try module.function("ditRmsScaleConvrot256QuantI8"),
            .dit_rms_gate_res_add = try module.function("ditRmsGateResidualAdd"),
            .dit_rms_norm_f32 = try module.function("ditRmsNormF32"),
            .dit_qkv_rms_rope_256 = try module.function("ditQkvRmsRope256"),
            .fa_k_mean_256 = try module.function("flashAttnKMean256"),
            .fa_quant_q_256 = try module.function("flashAttnQuantQ256"),
            .fa_quant_k_256 = try module.function("flashAttnQuantK256"),
            .fa_quant_v_256 = try module.function("flashAttnQuantV256"),
            .fa_int8_imma_256 = try module.function("flashAttnInt8Imma256"),
            .dit_add_bias_f32 = try module.function("ditAddBiasF32"),
            .dit_adaln_split4 = try module.function("ditAdalnSplit4"),
        };
    }

    /// Unload the compiled CUDA module.
    pub fn unload(self: *KernelFns) void {
        self.module.unload() catch |err| log.warn("image_gen module unload failed: {t}", .{err});
        self.* = undefined;
    }

    /// Tile height (`BM`) of `convrotGemmInt8Imma` (updated centrally for all callers).
    pub const convrot_gemm_bm: u32 = 128;
    /// Tile width (`BN`) of `convrotGemmInt8Imma`.
    pub const convrot_gemm_bn: u32 = 128;

    /// Launch `convrotGemmInt8Imma` on pre-quantized INT8 activations `scratch_xq`/`scratch_xs`.
    pub fn launchConvrotGemmInt8(
        self: *const KernelFns,
        scratch_xq: DevicePtr,
        scratch_xs: DevicePtr,
        w_q: DevicePtr,
        w_s: DevicePtr,
        residual: DevicePtr,
        gate_prefix: DevicePtr,
        gate_target: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        m_cols: u32,
        k_dim: u32,
        prefix_len: u32,
        epilogue: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        try cuda.launch(self.convrot_gemm_int8, .{
            .grid = .{
                .x = (m_cols + convrot_gemm_bn - 1) / convrot_gemm_bn,
                .y = (n_rows + convrot_gemm_bm - 1) / convrot_gemm_bm,
            },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{
            scratch_xq,
            scratch_xs,
            w_q,
            w_s,
            residual,
            gate_prefix,
            gate_target,
            out,
            n_rows,
            m_cols,
            k_dim,
            prefix_len,
            epilogue,
        });
    }

    /// Launch fused ConvRot-256 + rowwise INT8 quant + `IMMA.16832` GEMM.
    pub fn launchConvrotLinear(
        self: *const KernelFns,
        x: DevicePtr,
        scratch_xq: DevicePtr,
        scratch_xs: DevicePtr,
        w_q: DevicePtr,
        w_s: DevicePtr,
        residual: DevicePtr,
        gate_prefix: DevicePtr,
        gate_target: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        m_cols: u32,
        k_dim: u32,
        prefix_len: u32,
        epilogue: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        try cuda.launch(self.convrot256_quant_i8, .{
            .grid = .{ .x = n_rows },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ x, scratch_xq, scratch_xs, k_dim });

        try self.launchConvrotGemmInt8(
            scratch_xq,
            scratch_xs,
            w_q,
            w_s,
            residual,
            gate_prefix,
            gate_target,
            out,
            n_rows,
            m_cols,
            k_dim,
            prefix_len,
            epilogue,
            stream,
        );
    }

    /// Launch `convrotGemmInt8Imma` for a `LinearI8Offsets` weight pair with optional ungated residual.
    pub fn launchLinearI8(
        self: *const KernelFns,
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
        try self.launchConvrotGemmInt8(
            xq,
            xs,
            w_dev + lin.w_q,
            w_dev + lin.w_s,
            residual,
            0,
            0,
            out,
            n_rows,
            m_cols,
            k_dim,
            0,
            epilogue,
            stream,
        );
    }

    /// Launch dense BF16-weight GEMM (`ditBf16Gemm`) with optional fused activation (`act`: 0=none, 1=SiLU, 2=GELU-tanh).
    pub fn launchBf16Gemm(
        self: *const KernelFns,
        x: DevicePtr,
        w: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        m_cols: u32,
        k_dim: u32,
        act: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        try cuda.launch(self.dit_bf16_gemm, .{
            .grid = .{ .x = (m_cols + 63) / 64, .y = (n_rows + 63) / 64 },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ x, w, out, n_rows, m_cols, k_dim, act });
    }

    /// Launch ConvRot-space BF16 DiT LoRA delta accumulation:
    /// `out += [gate *] scale * ((x_deq @ a_rot^T) @ b^T)`.
    pub fn launchDitLoraDelta(
        self: *const KernelFns,
        xq: DevicePtr,
        xs: DevicePtr,
        a_rot: DevicePtr,
        b_bf16: DevicePtr,
        h_scratch: DevicePtr,
        gate_prefix: DevicePtr,
        gate_target: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        m_cols: u32,
        k_dim: u32,
        rank: u32,
        rank_pad: u32,
        prefix_len: u32,
        epilogue: u32,
        scale: f32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        try cuda.launch(self.dit_lora_down, .{
            .grid = .{ .x = (rank_pad + 63) / 64, .y = (n_rows + 63) / 64 },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ xq, xs, a_rot, h_scratch, n_rows, rank, rank_pad, k_dim });

        try cuda.launch(self.dit_lora_up_add, .{
            .grid = .{ .x = (m_cols + 63) / 64, .y = (n_rows + 63) / 64 },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ h_scratch, b_bf16, gate_prefix, gate_target, out, n_rows, m_cols, rank_pad, prefix_len, epilogue, scale });
    }

    /// Launch `ditDequantInvConvrot256`: `(x_q, x_scale)` -> unrotated `f32` (`#186`, LoKr active path only).
    pub fn launchDequantInvConvrot256(
        self: *const KernelFns,
        xq: DevicePtr,
        xs: DevicePtr,
        out_f32: DevicePtr,
        n_rows: u32,
        k_dim: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        try cuda.launch(self.dit_dequant_inv_convrot, .{
            .grid = .{ .x = n_rows },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ xq, xs, out_f32, k_dim });
    }

    /// Launch factorized Kronecker LoKr delta accumulation (`#186`):
    /// - Full `w2`: `T[n_rows*q1, p2] = x[n_rows*q1, q2] @ w2^T`, then `out += scale * [gate *] (w1 @ T)`.
    /// - Factorized `w2 = w2_a @ w2_b`: `H = x @ w2_b^T`, `T = H @ w2_a^T`, then `out += scale * [gate *] (w1 @ T)`.
    pub fn launchDitLokrDelta(
        self: *const KernelFns,
        x_f32: DevicePtr,
        w1_f32: DevicePtr,
        w2_or_b_bf16: DevicePtr,
        w2_a_bf16: DevicePtr,
        h_scratch: DevicePtr,
        t_scratch: DevicePtr,
        gate_prefix: DevicePtr,
        gate_target: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        p1: u32,
        q1: u32,
        p2: u32,
        q2: u32,
        r2_pad: u32,
        prefix_len: u32,
        epilogue: u32,
        scale: f32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        const t_rows: u32 = n_rows * q1;
        if (r2_pad > 0) {
            // Factorized LoKr: H[n*q1, r2_pad] = x[n*q1, q2] @ w2_b[r2_pad, q2]^T
            try self.launchBf16Gemm(x_f32, w2_or_b_bf16, h_scratch, t_rows, r2_pad, q2, 0, stream);
            // T[n*q1, p2] = H[n*q1, r2_pad] @ w2_a[p2, r2_pad]^T
            try self.launchBf16Gemm(h_scratch, w2_a_bf16, t_scratch, t_rows, p2, r2_pad, 0, stream);
        } else {
            // Full-matrix LoKr: T[n*q1, p2] = x[n*q1, q2] @ w2[p2, q2]^T
            try self.launchBf16Gemm(x_f32, w2_or_b_bf16, t_scratch, t_rows, p2, q2, 0, stream);
        }
        const m_cols: u32 = p1 * p2;
        try cuda.launch(self.dit_lokr_contract_add, .{
            .grid = .{ .x = (m_cols + 255) / 256, .y = n_rows },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ t_scratch, w1_f32, gate_prefix, gate_target, out, n_rows, p1, q1, p2, prefix_len, epilogue, scale });
    }

    /// Launch broadcast row-bias addition (`ditAddBiasF32`: `x[r, c] += bias[c]`).
    pub fn launchAddBiasF32(
        self: *const KernelFns,
        x: DevicePtr,
        bias: DevicePtr,
        n_rows: u32,
        dim: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        try cuda.launch(self.dit_add_bias_f32, .{
            .grid = .{ .x = (n_rows * dim + 255) / 256 },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ x, bias, n_rows, dim });
    }

    /// CTA tile height (`M`, output pixels) for `vaeConv2dHmma`.
    pub const vae_conv_bm: u32 = 128;
    /// CTA tile width (`N`, output channels) for `vaeConv2dHmma`.
    pub const vae_conv_bn: u32 = 128;

    /// Launch BF16 Tensor Core implicit-GEMM `Conv2d` (`vaeConv2dHmma`).
    pub fn launchVaeConv2d(
        self: *const KernelFns,
        x: DevicePtr,
        w: DevicePtr,
        bias: DevicePtr,
        residual: DevicePtr,
        out: DevicePtr,
        h_in: u32,
        w_in: u32,
        c_in: u32,
        h_out: u32,
        w_out: u32,
        c_out: u32,
        k_size: u32,
        stride: u32,
        add_res: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        const n_out_pix = h_out * w_out;
        try cuda.launch(self.vae_conv2d_hmma, .{
            .grid = .{
                .x = (c_out + vae_conv_bn - 1) / vae_conv_bn,
                .y = (n_out_pix + vae_conv_bm - 1) / vae_conv_bm,
            },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{
            x,
            w,
            bias,
            residual,
            out,
            h_in,
            w_in,
            c_in,
            h_out,
            w_out,
            c_out,
            k_size,
            stride,
            add_res,
        });
    }

    /// Launch single-head BF16 Tensor Core FlashAttention (`vaeMidAttn1Head`, `#107`).
    pub fn launchVaeMidAttn(
        self: *const KernelFns,
        qkv: DevicePtr,
        out: DevicePtr,
        n_pix: u32,
        d_dim: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        try cuda.launch(self.vae_mid_attn, .{
            .grid = .{ .x = (n_pix + 31) / 32, .y = (d_dim + 511) / 512 },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ qkv, out, n_pix, d_dim });
    }

    /// Launch 2-pass parallel vectorized 32-group GroupNorm + optional SiLU (`#107`).
    /// `stats_dev` must point to a 256-byte scratch buffer (`[32][2]f32`).
    pub fn launchVaeGroupNorm32(
        self: *const KernelFns,
        x: DevicePtr,
        stats_dev: DevicePtr,
        weight: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        n_pix: u32,
        c_total: u32,
        apply_silu: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        try cuda.memory.memsetD8Async(stats_dev, 0, 256, stream);
        const n_splits: u32 = @max(1, @min((n_pix + 1023) / 1024, 32));
        try cuda.launch(self.vae_gn32_stats, .{
            .grid = .{ .x = n_splits, .y = 32 },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ x, stats_dev, n_pix, c_total });

        const total_v4: u32 = n_pix * (c_total >> 2);
        try cuda.launch(self.vae_gn32_silu, .{
            .grid = .{ .x = (total_v4 + 255) / 256 },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ x, stats_dev, weight, bias, out, n_pix, c_total, apply_silu });
    }

    /// Scratch byte layout required by `launchFlashAttnInt8`.
    pub const AttnScratch = struct {
        off_k_mean: u64,
        off_q_q: u64,
        off_q_s: u64,
        off_k_q: u64,
        off_k_s: u64,
        off_v_qt: u64,
        off_v_s: u64,
        total_bytes: u64,

        /// Compute 256-byte aligned scratch offsets for `(s_q, s_kv, n_head)` (`d_head = 128`).
        pub fn init(s_q: u32, s_kv: u32, n_head: u32) AttnScratch {
            return initForDim(s_q, s_kv, n_head, 128);
        }

        /// Compute 256-byte aligned scratch offsets for arbitrary `d_head` (`128` or `256`).
        pub fn initForDim(s_q: u32, s_kv: u32, n_head: u32, d_head: u32) AttnScratch {
            const h: u64 = n_head;
            const d: u64 = d_head;
            const sq: u64 = s_q;
            const skv: u64 = s_kv;
            const n_tiles: u64 = (skv + 63) / 64;
            var cur: u64 = 0;
            const off_k_mean = cur;
            cur = alignUp(cur + h * d * @sizeOf(f32), 256);
            const off_q_q = cur;
            cur = alignUp(cur + h * sq * d, 256);
            const off_q_s = cur;
            cur = alignUp(cur + h * sq * @sizeOf(f32), 256);
            const off_k_q = cur;
            cur = alignUp(cur + h * skv * d, 256);
            const off_k_s = cur;
            cur = alignUp(cur + h * skv * @sizeOf(f32), 256);
            const off_v_qt = cur;
            cur = alignUp(cur + h * n_tiles * d * 64, 256);
            const off_v_s = cur;
            cur = alignUp(cur + h * n_tiles * d * @sizeOf(f32), 256);
            return .{
                .off_k_mean = off_k_mean,
                .off_q_q = off_q_q,
                .off_q_s = off_q_s,
                .off_k_q = off_k_q,
                .off_k_s = off_k_s,
                .off_v_qt = off_v_qt,
                .off_v_s = off_v_s,
                .total_bytes = cur,
            };
        }
    };

    /// Launch pure INT8 Tensor Core FlashAttention (`d_head = 128`, SmoothK + `IMMA.16832`).
    pub fn launchFlashAttnInt8(
        self: *const KernelFns,
        q: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        scratch_dev: DevicePtr,
        scratch: AttnScratch,
        out: DevicePtr,
        s_q: u32,
        s_kv: u32,
        n_head: u32,
        attn_scale: f32,
        is_causal: bool,
        causal_offset: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        const n_tiles: u32 = (s_kv + 63) / 64;
        const d_km = scratch_dev + scratch.off_k_mean;
        const d_qq = scratch_dev + scratch.off_q_q;
        const d_qs = scratch_dev + scratch.off_q_s;
        const d_kq = scratch_dev + scratch.off_k_q;
        const d_ks = scratch_dev + scratch.off_k_s;
        const d_vq = scratch_dev + scratch.off_v_qt;
        const d_vs = scratch_dev + scratch.off_v_s;

        const k_splits: u32 = @max(1, @min((s_kv + 255) / 256, 16));
        try cuda.memory.memsetD8Async(d_km, 0, @as(usize, n_head) * 128 * @sizeOf(f32), stream);
        try cuda.launch(self.fa_k_mean_128, .{
            .grid = .{ .x = k_splits, .y = n_head },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ k, d_km, s_kv, n_head });

        try cuda.launch(self.fa_quant_q_128, .{
            .grid = .{ .x = (s_q + 7) / 8, .y = n_head },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ q, d_qq, d_qs, s_q, n_head, attn_scale });

        try cuda.launch(self.fa_quant_k_128, .{
            .grid = .{ .x = (s_kv + 7) / 8, .y = n_head },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ k, d_km, d_kq, d_ks, s_kv, n_head });

        try cuda.launch(self.fa_quant_v_128, .{
            .grid = .{ .x = n_tiles, .y = n_head },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ v, d_vq, d_vs, s_kv, n_head, n_tiles });

        try cuda.launch(self.fa_int8_imma_128, .{
            .grid = .{ .x = (s_q + 63) / 64, .y = n_head },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{
            d_qq,
            d_qs,
            d_kq,
            d_ks,
            d_vq,
            d_vs,
            out,
            s_q,
            s_kv,
            n_head,
            @as(u32, if (is_causal) 1 else 0),
            causal_offset,
        });
    }

    /// Launch pure INT8 Tensor Core FlashAttention (`d_head = 256`, SmoothK + `IMMA.16832`, Ideogram 4.6).
    pub fn launchFlashAttnInt8Dim256(
        self: *const KernelFns,
        q: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        scratch_dev: DevicePtr,
        scratch: AttnScratch,
        out: DevicePtr,
        s_q: u32,
        s_kv: u32,
        n_head: u32,
        attn_scale: f32,
        is_causal: bool,
        causal_offset: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        const d_qq = scratch_dev + scratch.off_q_q;
        const d_qs = scratch_dev + scratch.off_q_s;
        try cuda.launch(self.fa_quant_q_256, .{
            .grid = .{ .x = (s_q + 7) / 8, .y = n_head },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ q, d_qq, d_qs, s_q, n_head, attn_scale });

        try self.launchFlashAttnInt8Dim256PreQuantQ(
            k,
            v,
            n_head * 256,
            scratch_dev,
            scratch,
            out,
            s_q,
            s_kv,
            n_head,
            is_causal,
            causal_offset,
            stream,
        );
    }

    /// Launch `d_head = 256` INT8 FlashAttention with pre-quantized `(q_q, q_s)` in `scratch_dev`
    /// and arbitrary row stride `v_stride_elems` (e.g. `3 * n_head * 256` directly inside packed QKV, `#107`).
    pub fn launchFlashAttnInt8Dim256PreQuantQ(
        self: *const KernelFns,
        k: DevicePtr,
        v: DevicePtr,
        v_stride_elems: u32,
        scratch_dev: DevicePtr,
        scratch: AttnScratch,
        out: DevicePtr,
        s_q: u32,
        s_kv: u32,
        n_head: u32,
        is_causal: bool,
        causal_offset: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        const n_tiles: u32 = (s_kv + 63) / 64;
        const d_km = scratch_dev + scratch.off_k_mean;
        const d_qq = scratch_dev + scratch.off_q_q;
        const d_qs = scratch_dev + scratch.off_q_s;
        const d_kq = scratch_dev + scratch.off_k_q;
        const d_ks = scratch_dev + scratch.off_k_s;
        const d_vq = scratch_dev + scratch.off_v_qt;
        const d_vs = scratch_dev + scratch.off_v_s;

        const k_splits: u32 = @max(1, @min((s_kv + 255) / 256, 16));
        try cuda.memory.memsetD8Async(d_km, 0, @as(usize, n_head) * 256 * @sizeOf(f32), stream);
        try cuda.launch(self.fa_k_mean_256, .{
            .grid = .{ .x = k_splits, .y = n_head },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ k, d_km, s_kv, n_head });

        try cuda.launch(self.fa_quant_k_256, .{
            .grid = .{ .x = (s_kv + 7) / 8, .y = n_head },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ k, d_km, d_kq, d_ks, s_kv, n_head });

        try cuda.launch(self.fa_quant_v_256, .{
            .grid = .{ .x = n_tiles, .y = n_head, .z = 2 },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ v, d_vq, d_vs, s_kv, v_stride_elems, n_tiles });

        try cuda.launch(self.fa_int8_imma_256, .{
            .grid = .{ .x = (s_q + 63) / 64, .y = n_head },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{
            d_qq,
            d_qs,
            d_kq,
            d_ks,
            d_vq,
            d_vs,
            out,
            s_q,
            s_kv,
            n_head,
            @as(u32, if (is_causal) 1 else 0),
            causal_offset,
        });
    }
};

/// Shared packed VAE Conv2D weight/bias offsets and dimensions (`vae.zig`, `flux2_vae.zig`, `#167`).
pub const ConvOffsets = struct {
    w: u64,
    b: u64,
    c_in: u32,
    c_out: u32,
    k_size: u32,
};

/// Rounds `v` up to a power-of-two alignment boundary `a`.
pub fn alignUp(v: u64, a: u64) u64 {
    return std.mem.alignForward(u64, v, a);
}

/// Rounds an `f32` value to raw IEEE-754 BF16 bits using round-to-nearest-even.
pub fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% (0x7fff + lsb)) >> 16);
}

/// Rounds an `f32` value to the nearest representable BF16 value (returned as `f32`).
pub fn bf16Round(x: f32) f32 {
    return @bitCast(@as(u32, f32ToBf16Bits(x)) << 16);
}

/// Reads scalar element `idx` from raw Safetensors bytes as BF16 bits.
/// When `round_rne` is `true`, `F32`/`F16` values use round-to-nearest-even; otherwise they truncate.
pub fn readScalarBf16(raw: []const u8, dtype: weights.safetensors.DType, idx: usize, comptime round_rne: bool) u16 {
    return switch (dtype) {
        .bf16 => std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little),
        .f32 => if (round_rne)
            f32ToBf16Bits(@bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)))
        else
            @truncate(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little) >> 16),
        .f16 => blk: {
            const f: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little))));
            break :blk if (round_rne) f32ToBf16Bits(f) else @truncate(@as(u32, @bitCast(f)) >> 16);
        },
        .i8, .u8, .i16, .i32, .i64 => 0,
    };
}

/// Repacks `[c_out, c_in, n_taps]` Safetensors conv weights into `[c_out, n_taps, alignUp(c_in, 16)]` BF16
/// for `vaeConv2dHmma` (`HMMA.16816` implicit-GEMM layout).
pub fn packConvWeightsBf16(
    raw: []const u8,
    dtype: weights.safetensors.DType,
    c_out: usize,
    c_in: usize,
    n_taps: usize,
    out_u16: []u16,
    comptime round_rne: bool,
) void {
    const c_in_pad: usize = @intCast(alignUp(c_in, 16));
    std.debug.assert(out_u16.len == c_out * n_taps * c_in_pad);
    @memset(out_u16, 0);
    for (0..c_out) |oc| {
        for (0..c_in) |ic| {
            const src_base = (oc * c_in + ic) * n_taps;
            for (0..n_taps) |tap| {
                out_u16[(oc * n_taps + tap) * c_in_pad + ic] = readScalarBf16(raw, dtype, src_base + tap, round_rne);
            }
        }
    }
}

/// CPU reference implementation of ComfyUI `convrot` (`H_256 = (1/16) * H_4^{otimes 4}`)
/// where `H_4[i, j] = -1` iff `i + j == 3` and `+1` otherwise.
pub fn convrot256Cpu(v: *[convrot_group_size]f32) void {
    var stride: usize = 1;
    while (stride < convrot_group_size) : (stride *= 4) {
        const block = stride * 4;
        var base: usize = 0;
        while (base < convrot_group_size) : (base += block) {
            for (0..stride) |j| {
                const a = v[base + j];
                const b = v[base + j + stride];
                const c = v[base + j + 2 * stride];
                const d = v[base + j + 3 * stride];
                const s = (a + b) + (c + d);
                v[base + j] = s - 2.0 * d;
                v[base + j + stride] = s - 2.0 * c;
                v[base + j + 2 * stride] = s - 2.0 * b;
                v[base + j + 3 * stride] = s - 2.0 * a;
            }
        }
    }
    for (0..convrot_group_size) |i| v[i] *= 0.0625;
}

test "convrot256 is exact self-inverse orthogonal and spreads outliers" {
    var x: [convrot_group_size]f32 = undefined;
    var w: [convrot_group_size]f32 = undefined;
    var s: u32 = 0x51A7_2026;
    for (0..convrot_group_size) |i| {
        s = s *% 1664525 +% 1013904223;
        x[i] = (@as(f32, @floatFromInt(s >> 8)) / 16777216.0 - 0.5) * 2.0;
        s = s *% 1664525 +% 1013904223;
        w[i] = (@as(f32, @floatFromInt(s >> 8)) / 16777216.0 - 0.5) * 2.0;
    }
    x[17] = 42.0;

    var dot_orig: f64 = 0;
    for (0..convrot_group_size) |i| dot_orig += @as(f64, x[i]) * @as(f64, w[i]);

    var x_rot = x;
    var w_rot = w;
    convrot256Cpu(&x_rot);
    convrot256Cpu(&w_rot);

    var dot_rot: f64 = 0;
    var max_rot: f32 = 0;
    for (0..convrot_group_size) |i| {
        dot_rot += @as(f64, x_rot[i]) * @as(f64, w_rot[i]);
        max_rot = @max(max_rot, @abs(x_rot[i]));
    }
    try std.testing.expectApproxEqAbs(dot_orig, dot_rot, 1e-3);
    // Peak 42.0 compressed by ~16x (< 4.5).
    try std.testing.expect(max_rot < 4.5);

    // H_256 is symmetric and exact self-inverse: H_256(H_256(x)) == x.
    convrot256Cpu(&x_rot);
    for (0..convrot_group_size) |i| {
        try std.testing.expectApproxEqAbs(x[i], x_rot[i], 1e-4);
    }
}

test {
    _ = png;
    _ = taylorseer;
    _ = dicache;
    _ = events;
    _ = region;
    _ = preview;
    _ = schedule;
    _ = vram_plan;
    _ = vae;
    _ = vae_tile;
    _ = lora;
    _ = lora_lokr;
    _ = qwen_image21;
    _ = pipeline;
    _ = @import("pipeline_helpers.zig");
    _ = @import("pipeline_test.zig");
}
