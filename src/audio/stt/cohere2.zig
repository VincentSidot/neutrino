//! Pure-Zig CUDA Driver API runner for **Cohere Transcribe 2.0 Nano** (`#73`).
//!
//! Residency lifecycle:
//! - `open()` parses GGUF metadata, validates all 915 tensors, loads `fe.window`
//!   & `fe.mel_fb`, pre-folds encoder Conv BatchNorm scales/biases on CPU, and
//!   loads the compiled `kernels_stt.cubin` module (**0 MiB VRAM at rest**).
//! - On first `transcribe()`, weights are staged into page-locked host RAM
//!   (`pinned_host`, ~284 MiB Q4_K or ~504 MiB Q8_0) and DMA'd onto GPU
//!   (~12–20 ms over PCIe 4.0 x16).
//! - Integrates with `VramArbiter` via `ResidencyHook` so `ElasticExpertPool`
//!   slabs are borrowed under the 22 GiB ceiling and restored on idle TTL
//!   eviction (`evictFromGpu`) or immediate release (`idle_ttl_ms == 0`).

const std = @import("std");
const log = std.log.scoped(.stt);
const cuda = @import("cuda");
const audio = @import("../root.zig");
const wav = @import("../wav.zig");
const mel = @import("../mel.zig");
const gguf_mod = @import("cohere2_gguf.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const TensorRef = gguf_mod.TensorRef;

/// Hard card-wide VRAM ceiling (22 GiB) matching `AGENTS.md` machine safety.
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;

/// Unified host-level VRAM residency callback (`cuda.transfer.ResourceHook`).
pub const ResidencyHook = cuda.transfer.ResourceHook;

/// Errors returned while opening or running `Cohere2Stt`.
pub const Error = error{
    OutOfMemory,
    VramLimitExceeded,
    UnsupportedWeightFormat,
    AudioTooShort,
    ReadFailed,
} || cuda.Error || gguf_mod.Error || mel.Error;

/// Compiled Cohere Transcribe 2.0 Nano GPU Speech-to-Text engine.
pub const Cohere2Stt = struct {
    gpa: Allocator,
    io: std.Io,
    path: []u8,
    model: gguf_mod.LoadedModel,
    weights_bytes: u64,
    /// Pre-folded BatchNorm `[enc_layers * enc_d_model]` scale & bias vectors on host.
    folded_bn_scale: []f32,
    folded_bn_bias: []f32,

    module: cuda.Module,
    fn_conv2d: cuda.Function,
    fn_sub_transpose: cuda.Function,
    fn_rms_norm: cuda.Function,
    fn_qk_norm_rope: cuda.Function,
    fn_glu: cuda.Function,
    fn_dw_conv_bn_silu: cuda.Function,
    fn_swiglu: cuda.Function,
    fn_residual_add: cuda.Function,
    fn_flash_attn: cuda.Function,
    fn_matmul_q80: cuda.Function,
    fn_matmul_q4k: cuda.Function,
    fn_embed_q80: cuda.Function,
    fn_embed_q4k: cuda.Function,

    mu: std.Io.Mutex = .init,
    cuda_ctx: ?cuda.Context = null,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,
    keep_warm_in_vram: bool = true,
    debug_stats: bool = false,
    residency_hook: ?ResidencyHook = null,
    /// Lazily populated page-locked host copy of the GGUF tensor data section.
    pinned_weights: ?cuda.memory.HostBuffer = null,
    /// GPU resident weight buffer (`null` when evicted to `.pinned_host` / `.cold`).
    gpu_weights: ?DevicePtr = null,
    /// GPU resident folded BatchNorm `[2 * enc_layers * enc_d_model]` f32 buffer.
    gpu_bn: ?DevicePtr = null,

    /// Opens `gguf_path`, validates all 915 tensors, pre-folds BatchNorm constants,
    /// and loads `kernel_image` into the active CUDA context (**0 MiB weight VRAM**).
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        gguf_path: []const u8,
        kernel_image: [:0]const u8,
    ) Error!Cohere2Stt {
        var loaded = try gguf_mod.loadFile(gpa, io, gguf_path);
        errdefer loaded.deinit(gpa);

        const path_copy = try gpa.dupe(u8, gguf_path);
        errdefer gpa.free(path_copy);

        const bn = try computeFoldedBatchNorm(gpa, io, gguf_path, &loaded);
        errdefer {
            gpa.free(bn.scale);
            gpa.free(bn.bias);
        }

        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernel_image, &jit);
        errdefer module.unload() catch |err| {
            log.warn("stt module unload failed on errdefer: {t}", .{err});
        };

        return .{
            .gpa = gpa,
            .io = io,
            .path = path_copy,
            .model = loaded,
            .weights_bytes = loaded.file_size - loaded.data_offset,
            .folded_bn_scale = bn.scale,
            .folded_bn_bias = bn.bias,
            .cuda_ctx = cuda.Context.current() catch null,
            .module = module,
            .fn_conv2d = try module.function("sttConv2dRelu"),
            .fn_sub_transpose = try module.function("sttSubsampleTranspose"),
            .fn_rms_norm = try module.function("sttRmsNorm"),
            .fn_qk_norm_rope = try module.function("sttQkNormRope"),
            .fn_glu = try module.function("sttGlu"),
            .fn_dw_conv_bn_silu = try module.function("sttDepthwiseConv1dBnSilu"),
            .fn_swiglu = try module.function("sttSwiglu"),
            .fn_residual_add = try module.function("sttResidualAdd"),
            .fn_flash_attn = try module.function("sttFlashAttn"),
            .fn_matmul_q80 = try module.function("sttMatmulQ80"),
            .fn_matmul_q4k = try module.function("sttMatmulQ4K"),
            .fn_embed_q80 = try module.function("sttEmbedLookupQ80"),
            .fn_embed_q4k = try module.function("sttEmbedLookupQ4K"),
        };
    }

    /// Releases GPU weight buffers, pinned host mirror, CUDA module, and CPU metadata.
    pub fn deinit(self: *Cohere2Stt) void {
        self.evictFromGpu();
        if (self.pinned_weights) |buf| {
            cuda.memory.freeHost(buf) catch |err| {
                log.warn("stt freeHost failed: {t}", .{err});
            };
            self.pinned_weights = null;
        }
        self.module.unload() catch |err| {
            log.warn("stt module unload failed: {t}", .{err});
        };
        self.gpa.free(self.folded_bn_scale);
        self.gpa.free(self.folded_bn_bias);
        self.model.deinit(self.gpa);
        self.gpa.free(self.path);
        self.* = undefined;
    }

    /// Evicts resident GPU weight buffers back to `.pinned_host` RAM (0 MiB VRAM).
    /// Safe to pass directly as `VramArbiter.RegisterConfig.evictFn`.
    pub fn evictFromGpu(self: *Cohere2Stt) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| c.setCurrent() catch |err| log.warn("stt setCurrent on evict failed: {t}", .{err});
        self.freeGpuWeightsLocked();
    }

    /// Type-erased eviction callback compatible with `VramArbiter.EvictFn`.
    /// Uses `tryLock()` to avoid AB-BA deadlock when a foreground `transcribe()` owns `self.mu`.
    pub fn evictCallback(ctx: *anyopaque) void {
        const self: *Cohere2Stt = @ptrCast(@alignCast(ctx));
        if (!self.mu.tryLock()) return;
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| c.setCurrent() catch |err| log.warn("stt setCurrent on evict failed: {t}", .{err});
        self.freeGpuWeightsLocked();
    }

    /// Non-reentrant async preload callback for `VramArbiter` `DmaWorker.copy_stream` (`#88` Lot 3.4).
    /// Uses `tryLock()` so speculative background DMA never deadlocks with foreground `acquireResource`.
    pub fn preloadCallback(ctx: *anyopaque, copy_stream: ?cuda.Stream) bool {
        const self: *Cohere2Stt = @ptrCast(@alignCast(ctx));
        if (!self.mu.tryLock()) return false;
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| c.setCurrent() catch return false;
        self.ensureGpuWeightsOnStreamLocked(0, copy_stream) catch return false;
        return true;
    }

    /// Returns a pluggable `audio.SttBackend` handle for `src/serve/audio_http.zig`.
    pub fn asSttBackend(self: *Cohere2Stt) audio.SttBackend {
        const adapter = struct {
            fn transcribeErased(
                ctx: *anyopaque,
                gpa: Allocator,
                req: audio.TranscriptionRequest,
            ) audio.BackendError!audio.TranscriptionResult {
                const stt: *Cohere2Stt = @ptrCast(@alignCast(ctx));
                return stt.transcribe(gpa, req) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.AudioTooShort, error.EmptyAudio => return error.InvalidAudio,
                    else => return error.BackendFailed,
                };
            }
        };
        return .{
            .ctx = self,
            .model_name = "cohere-transcribe-2.0-nano",
            .transcribeFn = adapter.transcribeErased,
        };
    }

    /// Runs full end-to-end Speech-to-Text transcription on mono float PCM audio.
    pub fn transcribe(
        self: *Cohere2Stt,
        gpa: Allocator,
        req: audio.TranscriptionRequest,
    ) Error!audio.TranscriptionResult {
        if (req.pcm.len == 0) return error.AudioTooShort;

        const t0_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();

        // 1. Resample to 16 kHz if needed & compute log-mel spectrogram on CPU (~1 ms).
        const target_sr = self.model.params.mel_cfg.sample_rate;
        var resampled_opt: ?wav.MonoAudio = null;
        defer if (resampled_opt) |*buf| buf.deinit(gpa);
        const pcm_16k: []const f32 = if (req.sample_rate != target_sr) blk: {
            resampled_opt = try wav.resampleLinear(gpa, req.pcm, req.sample_rate, target_sr);
            break :blk resampled_opt.?.samples;
        } else req.pcm;

        var spec = try mel.compute(gpa, &self.model.filterbank, pcm_16k);
        defer spec.deinit(gpa);
        if (spec.n_frames < 8) return error.AudioTooShort;

        // 2. Acquire GPU residency (mutex-serialized per engine instance).
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| try c.setCurrent();

        const scratch_layout = computeScratchLayout(self.model.params, spec.n_frames);
        const need_vram = self.weights_bytes + self.bnBytes() + scratch_layout.total_bytes;

        var hook_acquired = false;
        if (self.residency_hook) |hk| {
            if (!hk.acquireFn(hk.ctx, need_vram)) return error.VramLimitExceeded;
            hook_acquired = true;
        }
        defer if (hook_acquired) {
            if (self.residency_hook) |hk| {
                hk.releaseFn(hk.ctx, self.keep_warm_in_vram and self.gpu_weights != null);
            }
        };

        try self.ensureGpuWeightsLocked(scratch_layout.total_bytes);
        defer if (!self.keep_warm_in_vram) self.freeGpuWeightsLocked();

        const scratch_dev = try cuda.memory.alloc(scratch_layout.total_bytes);
        defer cuda.memory.free(scratch_dev) catch |err| {
            log.warn("stt scratch free failed: {t}", .{err});
        };

        // 3. Run 8x Conv2D subsampling + 24L FastConformer encoder + 4L GQA/cross decoder.
        const gen_ids = try self.runEncoderDecoderLocked(
            gpa,
            self.gpu_weights.?,
            self.gpu_bn.?,
            scratch_dev,
            scratch_layout,
            spec,
            req.language,
            req.clean_mode,
        );
        defer gpa.free(gen_ids);

        const text = try self.model.tokenizer.decode(gpa, gen_ids);
        errdefer gpa.free(text);
        const lang = try gpa.dupe(u8, req.language orelse "auto");
        errdefer gpa.free(lang);

        const t1_ns = std.Io.Timestamp.now(self.io, .awake).toNanoseconds();
        const elapsed_ms: f64 = @as(f64, @floatFromInt(t1_ns - t0_ns)) / 1_000_000.0;

        return .{
            .text = text,
            .language = lang,
            .elapsed_ms = elapsed_ms,
        };
    }

    fn bnBytes(self: *const Cohere2Stt) u64 {
        return (@as(u64, self.folded_bn_scale.len) + @as(u64, self.folded_bn_bias.len)) * @sizeOf(f32);
    }

    fn freeGpuWeightsLocked(self: *Cohere2Stt) void {
        if (self.gpu_weights) |w| {
            cuda.memory.free(w) catch |err| {
                log.warn("stt gpu_weights free failed: {t}", .{err});
            };
            self.gpu_weights = null;
        }
        if (self.gpu_bn) |b| {
            cuda.memory.free(b) catch |err| {
                log.warn("stt gpu_bn free failed: {t}", .{err});
            };
            self.gpu_bn = null;
        }
    }

    fn ensureGpuWeightsLocked(self: *Cohere2Stt, scratch_bytes: u64) Error!void {
        return self.ensureGpuWeightsOnStreamLocked(scratch_bytes, null);
    }

    fn ensureGpuWeightsOnStreamLocked(self: *Cohere2Stt, scratch_bytes: u64, copy_stream: ?cuda.Stream) Error!void {
        if (self.gpu_weights != null and self.gpu_bn != null) return;

        // Populate page-locked host mirror once on first use.
        if (self.pinned_weights == null) {
            const host_buf = try cuda.memory.allocHost(self.weights_bytes);
            errdefer cuda.memory.freeHost(host_buf) catch |err| {
                log.warn("stt pinned host cleanup failed: {t}", .{err});
            };
            try readFileRangeExact(self.io, self.path, host_buf, self.model.data_offset);
            self.pinned_weights = host_buf;
        }

        // Enforce 22 GiB desktop VRAM ceiling before allocating GPU weight slab.
        const delta = self.weights_bytes + self.bnBytes() + scratch_bytes;
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, delta);

        const w_dev = try cuda.memory.alloc(self.weights_bytes);
        errdefer cuda.memory.free(w_dev) catch |err| {
            log.warn("stt w_dev cleanup failed: {t}", .{err});
        };
        if (copy_stream) |s| {
            try cuda.memory.copyHtoDAsync(w_dev, self.pinned_weights.?, s);
        } else {
            try cuda.memory.copyHtoD(w_dev, self.pinned_weights.?);
        }

        const bn_dev = try cuda.memory.alloc(self.bnBytes());
        errdefer cuda.memory.free(bn_dev) catch |err| {
            log.warn("stt bn_dev cleanup failed: {t}", .{err});
        };
        const scale_bytes = std.mem.sliceAsBytes(self.folded_bn_scale);
        const bias_bytes = std.mem.sliceAsBytes(self.folded_bn_bias);
        try cuda.memory.copyHtoD(bn_dev, scale_bytes);
        try cuda.memory.copyHtoD(bn_dev + scale_bytes.len, bias_bytes);
        if (copy_stream) |s| try s.synchronize();

        self.gpu_weights = w_dev;
        self.gpu_bn = bn_dev;
    }

    fn runEncoderDecoderLocked(
        self: *const Cohere2Stt,
        gpa: Allocator,
        w_dev: DevicePtr,
        bn_dev: DevicePtr,
        s_dev: DevicePtr,
        layout: ScratchLayout,
        spec: mel.Spectrogram,
        language_opt: ?[]const u8,
        clean_mode: bool,
    ) Error![]u32 {
        const p = self.model.params;
        const ts = self.model.tensors;
        const d_enc = p.enc_d_model;
        const ffn_enc = p.enc_ffn_dim;
        const d_dec = p.dec_d_model;
        const ffn_dec = p.dec_ffn_dim;
        const d_kv = p.dec_kv_heads * p.dec_head_dim;

        // ---- 1. Subsampling Conv2D frontend (8x time & freq downsampling) ----
        const d_mel = s_dev + layout.off_mel;
        const d_conv_a = s_dev + layout.off_conv_a;
        const d_conv_b = s_dev + layout.off_conv_b;
        const d_enc_x = s_dev + layout.off_enc_x;
        const d_enc_norm = s_dev + layout.off_enc_norm;
        const d_work_a = s_dev + layout.off_work_a;
        const d_work_b = s_dev + layout.off_work_b;
        const d_work_c = s_dev + layout.off_work_c;
        const d_work_d = s_dev + layout.off_work_d;

        // Transpose CPU mel `[n_mels, n_frames]` into Conv2D `[1, H=n_frames, W=n_mels]`
        // matching FastConformer / NeMo `(B, 1, T, F)` layout (`ne0 = F`, `ne1 = T`).
        const mel_tf = try gpa.alloc(f32, @as(usize, spec.n_frames) * @as(usize, spec.n_mels));
        defer gpa.free(mel_tf);
        for (0..spec.n_frames) |t| {
            for (0..spec.n_mels) |m| {
                mel_tf[t * spec.n_mels + m] = spec.data[m * spec.n_frames + t];
            }
        }
        try cuda.memory.copyHtoD(d_mel, std.mem.sliceAsBytes(mel_tf));

        const sc = p.subsampling_channels;
        const f0 = spec.n_mels;
        const t0 = spec.n_frames;
        const f1 = (f0 + 1) / 2;
        const t1 = (t0 + 1) / 2;
        const f2 = (f1 + 1) / 2;
        const t2 = (t1 + 1) / 2;
        const f3 = (f2 + 1) / 2;
        const t_enc = (t2 + 1) / 2;

        // conv.0: [1, H=t0, W=f0] -> [256, H=t1, W=f1] (3x3 s2 p1 + ReLU)
        try self.launchConv2d(d_mel, w_dev + ts.pre_conv0_w.offset, w_dev + ts.pre_conv0_b.offset, d_conv_a, 1, t0, f0, sc, t1, f1, 3, 3, 2, 1, 1, 1);
        // conv.2 (dw 3x3 s2 p1) -> conv.3 (pw 1x1 + ReLU): [256, t1, f1] -> [256, t2, f2]
        try self.launchConv2d(d_conv_a, w_dev + ts.pre_conv2_w.offset, w_dev + ts.pre_conv2_b.offset, d_conv_b, sc, t1, f1, sc, t2, f2, 3, 3, 2, 1, sc, 0);
        try self.launchConv2d(d_conv_b, w_dev + ts.pre_conv3_w.offset, w_dev + ts.pre_conv3_b.offset, d_conv_a, sc, t2, f2, sc, t2, f2, 1, 1, 1, 0, 1, 1);
        // conv.5 (dw 3x3 s2 p1) -> conv.6 (pw 1x1 + ReLU): [256, t2, f2] -> [256, t_enc, f3]
        try self.launchConv2d(d_conv_a, w_dev + ts.pre_conv5_w.offset, w_dev + ts.pre_conv5_b.offset, d_conv_b, sc, t2, f2, sc, t_enc, f3, 3, 3, 2, 1, sc, 0);
        try self.launchConv2d(d_conv_b, w_dev + ts.pre_conv6_w.offset, w_dev + ts.pre_conv6_b.offset, d_conv_a, sc, t_enc, f3, sc, t_enc, f3, 1, 1, 1, 0, 1, 1);

        // Transpose [256, t_enc, 16] -> [t_enc, 4096], then enc.pre.out (4096 -> 768 + bias)
        const pre_in = sc * f3;
        try cuda.launch(self.fn_sub_transpose, .{
            .grid = .{ .x = (t_enc * pre_in + 255) / 256 },
            .block = .{ .x = 256 },
        }, .{ d_conv_a, d_conv_b, sc, f3, t_enc });
        try self.launchMatmul(d_conv_b, w_dev, ts.pre_out_w, w_dev + ts.pre_out_b.offset, 1, d_enc_x, t_enc, d_enc, pre_in);
        if (self.debug_stats) try printDevStats(gpa, "pre_out", d_enc_x, @min(t_enc * d_enc, 8192));

        // ---- 2. 24 FastConformer Encoder Layers ----
        const enc_attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(p.enc_head_dim)));
        const bn_bias_base = bn_dev + @as(u64, self.folded_bn_scale.len) * @sizeOf(f32);

        for (ts.enc_layers, 0..) |lyr, l| {
            // (a) Macaron FF1: x += 0.5 * down(SwiGLU(gate(norm(x)), up(norm(x))))
            try self.launchRmsNorm(d_enc_x, w_dev + lyr.ff1_norm.offset, d_enc_norm, t_enc, d_enc, p.enc_rms_eps);
            try self.launchMatmul(d_enc_norm, w_dev, lyr.ff1_gate, w_dev + lyr.ff1_gate_bias.offset, 1, d_work_a, t_enc, ffn_enc, d_enc);
            try self.launchMatmul(d_enc_norm, w_dev, lyr.ff1_up, w_dev + lyr.ff1_up_bias.offset, 1, d_work_b, t_enc, ffn_enc, d_enc);
            try self.launchSwiglu(d_work_a, d_work_b, d_work_a, t_enc * ffn_enc);
            try self.launchMatmul(d_work_a, w_dev, lyr.ff1_down, w_dev + lyr.ff1_down_bias.offset, 1, d_work_b, t_enc, d_enc, ffn_enc);
            try self.launchResidualAdd(d_enc_x, d_work_b, p.ff_residual_scale, t_enc * d_enc);
            if (self.debug_stats and (l == 0 or l == 1 or l == 23)) {
                try printDevStats(gpa, "after_ff1", d_enc_x, @min(t_enc * d_enc, 4096));
            }

            // (b) Bidirectional MHSA with QK-Norm + RoPE
            try self.launchRmsNorm(d_enc_x, w_dev + lyr.attn_norm.offset, d_enc_norm, t_enc, d_enc, p.enc_rms_eps);
            try self.launchMatmul(d_enc_norm, w_dev, lyr.attn_q, 0, 0, d_work_a, t_enc, d_enc, d_enc);
            try self.launchMatmul(d_enc_norm, w_dev, lyr.attn_k, 0, 0, d_work_b, t_enc, d_enc, d_enc);
            try self.launchMatmul(d_enc_norm, w_dev, lyr.attn_v, 0, 0, d_work_c, t_enc, d_enc, d_enc);
            try self.launchQkNormRope(d_work_a, w_dev + lyr.attn_q_norm.offset, t_enc, p.enc_heads, p.enc_head_dim, 0, p.enc_rms_eps, p.enc_rope_theta, 1);
            try self.launchQkNormRope(d_work_b, w_dev + lyr.attn_k_norm.offset, t_enc, p.enc_heads, p.enc_head_dim, 0, p.enc_rms_eps, p.enc_rope_theta, 1);
            try self.launchFlashAttn(d_work_a, d_work_b, d_work_c, d_work_d, t_enc, t_enc, p.enc_heads, p.enc_heads, p.enc_head_dim, 0, 0, enc_attn_scale);
            try self.launchMatmul(d_work_d, w_dev, lyr.attn_out, w_dev + lyr.attn_out_bias.offset, 1, d_work_a, t_enc, d_enc, d_enc);
            try self.launchResidualAdd(d_enc_x, d_work_a, 1.0, t_enc * d_enc);
            if (self.debug_stats and (l == 0 or l == 1 or l == 23)) {
                try printDevStats(gpa, "after_attn", d_enc_x, @min(t_enc * d_enc, 4096));
            }

            // (c) Conformer Conv Module: RMSNorm -> pw1 -> GLU -> DWConv1D+BN+SiLU -> pw2
            try self.launchRmsNorm(d_enc_x, w_dev + lyr.conv_norm.offset, d_enc_norm, t_enc, d_enc, p.enc_rms_eps);
            try self.launchMatmul(d_enc_norm, w_dev, lyr.conv_pw1, w_dev + lyr.conv_pw1_bias.offset, 1, d_work_a, t_enc, d_enc * 2, d_enc);
            try cuda.launch(self.fn_glu, .{
                .grid = .{ .x = (t_enc * d_enc + 255) / 256 },
                .block = .{ .x = 256 },
            }, .{ d_work_a, d_work_b, t_enc, d_enc });
            const bn_off: u64 = @as(u64, l) * @as(u64, d_enc) * @sizeOf(f32);
            try cuda.launch(self.fn_dw_conv_bn_silu, .{
                .grid = .{ .x = (t_enc * d_enc + 255) / 256 },
                .block = .{ .x = 256 },
            }, .{
                d_work_b,
                w_dev + lyr.conv_dw.offset,
                w_dev + lyr.conv_dw_bias.offset,
                bn_dev + bn_off,
                bn_bias_base + bn_off,
                d_work_c,
                t_enc,
                d_enc,
                p.enc_conv_kernel,
            });
            try self.launchMatmul(d_work_c, w_dev, lyr.conv_pw2, w_dev + lyr.conv_pw2_bias.offset, 1, d_work_a, t_enc, d_enc, d_enc);
            try self.launchResidualAdd(d_enc_x, d_work_a, 1.0, t_enc * d_enc);
            if (self.debug_stats and (l == 0 or l == 1 or l == 23)) {
                try printDevStats(gpa, "after_conv", d_enc_x, @min(t_enc * d_enc, 4096));
            }

            // (d) Macaron FF2
            try self.launchRmsNorm(d_enc_x, w_dev + lyr.ff2_norm.offset, d_enc_norm, t_enc, d_enc, p.enc_rms_eps);
            try self.launchMatmul(d_enc_norm, w_dev, lyr.ff2_gate, w_dev + lyr.ff2_gate_bias.offset, 1, d_work_a, t_enc, ffn_enc, d_enc);
            try self.launchMatmul(d_enc_norm, w_dev, lyr.ff2_up, w_dev + lyr.ff2_up_bias.offset, 1, d_work_b, t_enc, ffn_enc, d_enc);
            try self.launchSwiglu(d_work_a, d_work_b, d_work_a, t_enc * ffn_enc);
            try self.launchMatmul(d_work_a, w_dev, lyr.ff2_down, w_dev + lyr.ff2_down_bias.offset, 1, d_work_b, t_enc, d_enc, ffn_enc);
            try self.launchResidualAdd(d_enc_x, d_work_b, p.ff_residual_scale, t_enc * d_enc);
            if (self.debug_stats and (l == 0 or l == 1 or l == 23)) {
                try printDevStats(gpa, "after_ff2", d_enc_x, @min(t_enc * d_enc, 4096));
            }
        }

        // ---- 3. Encoder Final Norm + Bridge (768 -> 1024) + Precompute Cross-KV ----
        const d_enc_mem = s_dev + layout.off_enc_mem;
        try self.launchRmsNorm(d_enc_x, w_dev + ts.enc_out_norm.offset, d_enc_norm, t_enc, d_enc, p.enc_rms_eps);
        try self.launchMatmul(d_enc_norm, w_dev, ts.enc_bridge, 0, 0, d_enc_mem, t_enc, d_dec, d_enc);
        if (self.debug_stats) {
            try printDevStats(gpa, "enc_x_final", d_enc_x, @min(t_enc * d_enc, 8192));
            try printDevStats(gpa, "enc_mem", d_enc_mem, @min(t_enc * d_dec, 8192));
        }

        const cross_layer_bytes: u64 = @as(u64, t_enc) * @as(u64, d_dec) * @sizeOf(f32);
        const d_cross_k_all = s_dev + layout.off_cross_k;
        const d_cross_v_all = s_dev + layout.off_cross_v;
        for (ts.dec_layers, 0..) |dlyr, l| {
            const ck = d_cross_k_all + @as(u64, l) * cross_layer_bytes;
            const cv = d_cross_v_all + @as(u64, l) * cross_layer_bytes;
            try self.launchMatmul(d_enc_mem, w_dev, dlyr.cross_k, 0, 0, ck, t_enc, d_dec, d_dec);
            try self.launchQkNormRope(ck, w_dev + dlyr.cross_k_norm.offset, t_enc, p.dec_heads, p.dec_head_dim, 0, p.dec_rms_eps, p.dec_rope_theta, 0);
            try self.launchMatmul(d_enc_mem, w_dev, dlyr.cross_v, 0, 0, cv, t_enc, d_dec, d_dec);
        }

        // ---- 4. Autoregressive 4-Layer GQA + Cross-Attention Decoder ----
        const prompt = self.model.tokenizer.buildPrompt(language_opt, clean_mode, true);
        const max_steps: u32 = @min(p.dec_max_length, layout.max_dec_steps);
        const self_layer_bytes: u64 = @as(u64, max_steps) * @as(u64, d_kv) * @sizeOf(f32);
        const d_self_k_all = s_dev + layout.off_self_k;
        const d_self_v_all = s_dev + layout.off_self_v;
        const d_dec_x = s_dev + layout.off_dec_x;
        const d_dec_norm = s_dev + layout.off_dec_norm;
        const d_logits = s_dev + layout.off_logits;
        const dec_attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(p.dec_head_dim)));

        const host_logits = try gpa.alloc(f32, p.vocab_size);
        defer gpa.free(host_logits);
        var generated: std.ArrayList(u32) = .empty;
        errdefer generated.deinit(gpa);

        var cur_tok: u32 = prompt[0];
        var step: u32 = 0;
        while (step < max_steps) : (step += 1) {
            try self.launchEmbedLookup(w_dev, ts.dec_emb, d_dec_x, cur_tok, d_dec);

            for (ts.dec_layers, 0..) |dlyr, l| {
                const sk_base = d_self_k_all + @as(u64, l) * self_layer_bytes;
                const sv_base = d_self_v_all + @as(u64, l) * self_layer_bytes;
                const step_kv_off: u64 = @as(u64, step) * @as(u64, d_kv) * @sizeOf(f32);

                // (a) Causal GQA Self-Attention (8Q / 4KV) + QK-Norm + RoPE
                try self.launchRmsNorm(d_dec_x, w_dev + dlyr.attn_norm.offset, d_dec_norm, 1, d_dec, p.dec_rms_eps);
                try self.launchMatmul(d_dec_norm, w_dev, dlyr.attn_q, 0, 0, d_work_a, 1, d_dec, d_dec);
                try self.launchMatmul(d_dec_norm, w_dev, dlyr.attn_k, 0, 0, sk_base + step_kv_off, 1, d_kv, d_dec);
                try self.launchMatmul(d_dec_norm, w_dev, dlyr.attn_v, 0, 0, sv_base + step_kv_off, 1, d_kv, d_dec);
                try self.launchQkNormRope(d_work_a, w_dev + dlyr.attn_q_norm.offset, 1, p.dec_heads, p.dec_head_dim, step, p.dec_rms_eps, p.dec_rope_theta, 1);
                try self.launchQkNormRope(sk_base + step_kv_off, w_dev + dlyr.attn_k_norm.offset, 1, p.dec_kv_heads, p.dec_head_dim, step, p.dec_rms_eps, p.dec_rope_theta, 1);
                try self.launchFlashAttn(d_work_a, sk_base, sv_base, d_work_b, 1, step + 1, p.dec_heads, p.dec_kv_heads, p.dec_head_dim, step, 1, dec_attn_scale);
                try self.launchMatmul(d_work_b, w_dev, dlyr.attn_o, 0, 0, d_work_a, 1, d_dec, d_dec);
                try self.launchResidualAdd(d_dec_x, d_work_a, 1.0, d_dec);

                // (b) Cross-Attention (8Q / 8KV over precomputed encoder memory) + QK-Norm (no RoPE)
                const ck = d_cross_k_all + @as(u64, l) * cross_layer_bytes;
                const cv = d_cross_v_all + @as(u64, l) * cross_layer_bytes;
                try self.launchRmsNorm(d_dec_x, w_dev + dlyr.cross_norm.offset, d_dec_norm, 1, d_dec, p.dec_rms_eps);
                try self.launchMatmul(d_dec_norm, w_dev, dlyr.cross_q, 0, 0, d_work_a, 1, d_dec, d_dec);
                try self.launchQkNormRope(d_work_a, w_dev + dlyr.cross_q_norm.offset, 1, p.dec_heads, p.dec_head_dim, 0, p.dec_rms_eps, p.dec_rope_theta, 0);
                try self.launchFlashAttn(d_work_a, ck, cv, d_work_b, 1, t_enc, p.dec_heads, p.dec_heads, p.dec_head_dim, 0, 0, dec_attn_scale);
                try self.launchMatmul(d_work_b, w_dev, dlyr.cross_o, 0, 0, d_work_a, 1, d_dec, d_dec);
                try self.launchResidualAdd(d_dec_x, d_work_a, 1.0, d_dec);

                // (c) SwiGLU FFN
                try self.launchRmsNorm(d_dec_x, w_dev + dlyr.ffn_norm.offset, d_dec_norm, 1, d_dec, p.dec_rms_eps);
                try self.launchMatmul(d_dec_norm, w_dev, dlyr.ffn_gate, 0, 0, d_work_a, 1, ffn_dec, d_dec);
                try self.launchMatmul(d_dec_norm, w_dev, dlyr.ffn_up, 0, 0, d_work_b, 1, ffn_dec, d_dec);
                try self.launchSwiglu(d_work_a, d_work_b, d_work_a, ffn_dec);
                try self.launchMatmul(d_work_a, w_dev, dlyr.ffn_down, 0, 0, d_work_b, 1, d_dec, ffn_dec);
                try self.launchResidualAdd(d_dec_x, d_work_b, 1.0, d_dec);
            }

            // Still feeding the 6-token prompt prefix: skip LM head until prompt ends.
            if (step + 1 < prompt.len) {
                cur_tok = prompt[step + 1];
                continue;
            }

            // Tied LM head projection: dec.out_norm -> dec.emb.weight -> greedy argmax.
            try self.launchRmsNorm(d_dec_x, w_dev + ts.dec_out_norm.offset, d_dec_norm, 1, d_dec, p.dec_rms_eps);
            try self.launchMatmul(d_dec_norm, w_dev, ts.dec_emb, 0, 0, d_logits, 1, p.vocab_size, d_dec);
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(host_logits), d_logits);

            var best_id: u32 = 0;
            var best_val: f32 = -std.math.inf(f32);
            for (host_logits, 0..) |v, idx| {
                if (v > best_val) {
                    best_val = v;
                    best_id = @intCast(idx);
                }
            }
            if (self.debug_stats and generated.items.len < 6) {
                log.debug("step={d} top1={d}({s}) logit={d:.3} eos={d:.3} nospeech={d:.3}", .{
                    step,
                    best_id,
                    if (best_id < self.model.tokenizer.tokens.len) self.model.tokenizer.tokens[best_id] else "?",
                    best_val,
                    host_logits[self.model.tokenizer.eos_id],
                    host_logits[self.model.tokenizer.nospeech_id],
                });
            }
            if (best_id == self.model.tokenizer.eos_id or best_id == self.model.tokenizer.nospeech_id) break;
            try generated.append(gpa, best_id);
            cur_tok = best_id;
        }

        return generated.toOwnedSlice(gpa);
    }

    fn launchConv2d(
        self: *const Cohere2Stt,
        inp: DevicePtr,
        w: DevicePtr,
        bias: DevicePtr,
        out: DevicePtr,
        c_in: u32,
        h_in: u32,
        w_in: u32,
        c_out: u32,
        h_out: u32,
        w_out: u32,
        k_h: u32,
        k_w: u32,
        stride: u32,
        pad: u32,
        groups: u32,
        apply_relu: u32,
    ) cuda.Error!void {
        const total = c_out * h_out * w_out;
        try cuda.launch(self.fn_conv2d, .{
            .grid = .{ .x = (total + 255) / 256 },
            .block = .{ .x = 256 },
        }, .{ inp, w, bias, out, c_in, h_in, w_in, c_out, h_out, w_out, k_h, k_w, stride, pad, groups, apply_relu });
    }

    fn launchRmsNorm(self: *const Cohere2Stt, inp: DevicePtr, w: DevicePtr, out: DevicePtr, rows: u32, d: u32, eps: f32) cuda.Error!void {
        try cuda.launch(self.fn_rms_norm, .{
            .grid = .{ .x = rows },
            .block = .{ .x = 256 },
        }, .{ inp, w, out, d, eps });
    }

    fn launchQkNormRope(
        self: *const Cohere2Stt,
        buf: DevicePtr,
        norm_w: DevicePtr,
        rows: u32,
        n_heads: u32,
        head_dim: u32,
        pos_offset: u32,
        eps: f32,
        rope_theta: f32,
        apply_rope: u32,
    ) cuda.Error!void {
        try cuda.launch(self.fn_qk_norm_rope, .{
            .grid = .{ .x = rows * n_heads },
            .block = .{ .x = 32 },
        }, .{ buf, norm_w, n_heads, head_dim, pos_offset, eps, rope_theta, apply_rope });
    }

    fn launchSwiglu(self: *const Cohere2Stt, gate: DevicePtr, up: DevicePtr, out: DevicePtr, n: u32) cuda.Error!void {
        try cuda.launch(self.fn_swiglu, .{
            .grid = .{ .x = (n + 255) / 256 },
            .block = .{ .x = 256 },
        }, .{ gate, up, out, n });
    }

    fn launchResidualAdd(self: *const Cohere2Stt, dst: DevicePtr, src: DevicePtr, scale: f32, n: u32) cuda.Error!void {
        try cuda.launch(self.fn_residual_add, .{
            .grid = .{ .x = (n + 255) / 256 },
            .block = .{ .x = 256 },
        }, .{ dst, src, scale, n });
    }

    fn launchFlashAttn(
        self: *const Cohere2Stt,
        q: DevicePtr,
        k: DevicePtr,
        v: DevicePtr,
        out: DevicePtr,
        t_q: u32,
        t_kv: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        q_pos_offset: u32,
        causal: u32,
        scale: f32,
    ) cuda.Error!void {
        try cuda.launch(self.fn_flash_attn, .{
            .grid = .{ .x = t_q * n_heads },
            .block = .{ .x = 32 },
        }, .{ q, k, v, out, t_q, t_kv, n_heads, n_kv_heads, head_dim, q_pos_offset, causal, scale });
    }

    fn launchMatmul(
        self: *const Cohere2Stt,
        x: DevicePtr,
        w_dev: DevicePtr,
        w_ref: TensorRef,
        bias: DevicePtr,
        has_bias: u32,
        y: DevicePtr,
        m_rows: u32,
        n_cols: u32,
        k_dim: u32,
    ) Error!void {
        const func = switch (w_ref.format) {
            .q8_0 => self.fn_matmul_q80,
            .q4_k => self.fn_matmul_q4k,
            else => return error.UnsupportedWeightFormat,
        };
        try cuda.launch(func, .{
            .grid = .{ .x = (n_cols + 3) / 4, .y = m_rows },
            .block = .{ .x = 128 },
        }, .{ x, w_dev + w_ref.offset, bias, y, m_rows, n_cols, k_dim, has_bias });
    }

    fn launchEmbedLookup(
        self: *const Cohere2Stt,
        w_dev: DevicePtr,
        emb_ref: TensorRef,
        out: DevicePtr,
        tok_id: u32,
        d_model: u32,
    ) Error!void {
        const func = switch (emb_ref.format) {
            .q8_0 => self.fn_embed_q80,
            .q4_k => self.fn_embed_q4k,
            else => return error.UnsupportedWeightFormat,
        };
        try cuda.launch(func, .{
            .grid = .{ .x = (d_model + 255) / 256 },
            .block = .{ .x = 256 },
        }, .{ w_dev + emb_ref.offset, out, tok_id, d_model });
    }
};

const ScratchLayout = struct {
    off_mel: u64,
    off_conv_a: u64,
    off_conv_b: u64,
    off_enc_x: u64,
    off_enc_norm: u64,
    off_work_a: u64,
    off_work_b: u64,
    off_work_c: u64,
    off_work_d: u64,
    off_enc_mem: u64,
    off_cross_k: u64,
    off_cross_v: u64,
    off_self_k: u64,
    off_self_v: u64,
    off_dec_x: u64,
    off_dec_norm: u64,
    off_logits: u64,
    max_dec_steps: u32,
    total_bytes: u64,
};

fn printDevStats(gpa: Allocator, label: []const u8, ptr: DevicePtr, n: u32) Error!void {
    const buf = try gpa.alloc(f32, n);
    defer gpa.free(buf);
    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(buf), ptr);
    var sum_sq: f64 = 0.0;
    var min_v: f32 = std.math.inf(f32);
    var max_v: f32 = -std.math.inf(f32);
    var nans: u32 = 0;
    for (buf) |v| {
        if (!std.math.isFinite(v)) {
            nans += 1;
            continue;
        }
        sum_sq += @as(f64, v) * @as(f64, v);
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    const rms = @sqrt(sum_sq / @as(f64, @floatFromInt(@max(n, 1))));
    log.debug("{s}: n={d} rms={d:.5} min={d:.4} max={d:.4} nans={d}", .{ label, n, rms, min_v, max_v, nans });
}

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

fn computeScratchLayout(p: gguf_mod.HyperParams, n_mel_frames: u32) ScratchLayout {
    const f0: u64 = p.mel_cfg.n_mels;
    const t0: u64 = n_mel_frames;
    const f1: u64 = (f0 + 1) / 2;
    const t1: u64 = (t0 + 1) / 2;
    const f2: u64 = (f1 + 1) / 2;
    const t2: u64 = (t1 + 1) / 2;
    const f3: u64 = (f2 + 1) / 2;
    const t_enc: u64 = (t2 + 1) / 2;
    const sc: u64 = p.subsampling_channels;
    const d_enc: u64 = p.enc_d_model;
    const ffn_enc: u64 = p.enc_ffn_dim;
    const d_dec: u64 = p.dec_d_model;
    const ffn_dec: u64 = p.dec_ffn_dim;
    const d_kv: u64 = @as(u64, p.dec_kv_heads) * @as(u64, p.dec_head_dim);
    const max_dec: u32 = p.dec_max_length;

    const work_elems = @max(@max(t_enc * ffn_enc, t_enc * d_enc * 2), ffn_dec);
    const conv_b_elems = @max(sc * f2 * t2, t_enc * sc * f3);

    var cur: u64 = 0;
    const off_mel = cur;
    cur = alignUp(cur + f0 * t0 * @sizeOf(f32), 256);
    const off_conv_a = cur;
    cur = alignUp(cur + sc * f1 * t1 * @sizeOf(f32), 256);
    const off_conv_b = cur;
    cur = alignUp(cur + conv_b_elems * @sizeOf(f32), 256);
    const off_enc_x = cur;
    cur = alignUp(cur + t_enc * d_enc * @sizeOf(f32), 256);
    const off_enc_norm = cur;
    cur = alignUp(cur + t_enc * d_enc * @sizeOf(f32), 256);
    const off_work_a = cur;
    cur = alignUp(cur + work_elems * @sizeOf(f32), 256);
    const off_work_b = cur;
    cur = alignUp(cur + work_elems * @sizeOf(f32), 256);
    const off_work_c = cur;
    cur = alignUp(cur + t_enc * d_enc * @sizeOf(f32), 256);
    const off_work_d = cur;
    cur = alignUp(cur + t_enc * d_enc * @sizeOf(f32), 256);
    const off_enc_mem = cur;
    cur = alignUp(cur + t_enc * d_dec * @sizeOf(f32), 256);
    const off_cross_k = cur;
    cur = alignUp(cur + @as(u64, p.dec_layers) * t_enc * d_dec * @sizeOf(f32), 256);
    const off_cross_v = cur;
    cur = alignUp(cur + @as(u64, p.dec_layers) * t_enc * d_dec * @sizeOf(f32), 256);
    const off_self_k = cur;
    cur = alignUp(cur + @as(u64, p.dec_layers) * @as(u64, max_dec) * d_kv * @sizeOf(f32), 256);
    const off_self_v = cur;
    cur = alignUp(cur + @as(u64, p.dec_layers) * @as(u64, max_dec) * d_kv * @sizeOf(f32), 256);
    const off_dec_x = cur;
    cur = alignUp(cur + d_dec * @sizeOf(f32), 256);
    const off_dec_norm = cur;
    cur = alignUp(cur + d_dec * @sizeOf(f32), 256);
    const off_logits = cur;
    cur = alignUp(cur + @as(u64, p.vocab_size) * @sizeOf(f32), 256);

    return .{
        .off_mel = off_mel,
        .off_conv_a = off_conv_a,
        .off_conv_b = off_conv_b,
        .off_enc_x = off_enc_x,
        .off_enc_norm = off_enc_norm,
        .off_work_a = off_work_a,
        .off_work_b = off_work_b,
        .off_work_c = off_work_c,
        .off_work_d = off_work_d,
        .off_enc_mem = off_enc_mem,
        .off_cross_k = off_cross_k,
        .off_cross_v = off_cross_v,
        .off_self_k = off_self_k,
        .off_self_v = off_self_v,
        .off_dec_x = off_dec_x,
        .off_dec_norm = off_dec_norm,
        .off_logits = off_logits,
        .max_dec_steps = max_dec,
        .total_bytes = cur,
    };
}

fn computeFoldedBatchNorm(
    gpa: Allocator,
    io: std.Io,
    path: []const u8,
    loaded: *const gguf_mod.LoadedModel,
) Error!struct { scale: []f32, bias: []f32 } {
    const n_layers = loaded.params.enc_layers;
    const d = loaded.params.enc_d_model;
    const total: usize = @as(usize, n_layers) * @as(usize, d);
    const scales = try gpa.alloc(f32, total);
    errdefer gpa.free(scales);
    const biases = try gpa.alloc(f32, total);
    errdefer gpa.free(biases);

    var file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.ReadFailed;
    defer file.close(io);

    const row_bytes: usize = @as(usize, d) * @sizeOf(f32);
    const tmp = try gpa.alloc(u8, row_bytes * 4);
    defer gpa.free(tmp);

    const bn_eps: f64 = 1.0e-5;
    for (loaded.tensors.enc_layers, 0..) |lyr, l| {
        const w_buf = tmp[0..row_bytes];
        const b_buf = tmp[row_bytes .. row_bytes * 2];
        const m_buf = tmp[row_bytes * 2 .. row_bytes * 3];
        const v_buf = tmp[row_bytes * 3 .. row_bytes * 4];
        try readOpenFileRangeExact(io, &file, w_buf, loaded.data_offset + lyr.conv_bn_weight.offset);
        try readOpenFileRangeExact(io, &file, b_buf, loaded.data_offset + lyr.conv_bn_bias.offset);
        try readOpenFileRangeExact(io, &file, m_buf, loaded.data_offset + lyr.conv_bn_mean.offset);
        try readOpenFileRangeExact(io, &file, v_buf, loaded.data_offset + lyr.conv_bn_var.offset);

        const base = l * @as(usize, d);
        for (0..d) |i| {
            const w: f64 = @as(f32, @bitCast(std.mem.readInt(u32, w_buf[i * 4 ..][0..4], .little)));
            const b: f64 = @as(f32, @bitCast(std.mem.readInt(u32, b_buf[i * 4 ..][0..4], .little)));
            const mean: f64 = @as(f32, @bitCast(std.mem.readInt(u32, m_buf[i * 4 ..][0..4], .little)));
            const variance: f64 = @as(f32, @bitCast(std.mem.readInt(u32, v_buf[i * 4 ..][0..4], .little)));
            const sc = w / @sqrt(variance + bn_eps);
            scales[base + i] = @floatCast(sc);
            biases[base + i] = @floatCast(b - mean * sc);
        }
    }
    return .{ .scale = scales, .bias = biases };
}

fn readFileRangeExact(io: std.Io, path: []const u8, dst: []u8, start_off: u64) Error!void {
    var file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.ReadFailed;
    defer file.close(io);
    try readOpenFileRangeExact(io, &file, dst, start_off);
}

fn readOpenFileRangeExact(io: std.Io, file: *std.Io.File, dst: []u8, start_off: u64) Error!void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = file.readPositionalAll(io, dst[done..], start_off + done) catch return error.ReadFailed;
        if (n == 0) return error.ReadFailed;
        done += n;
    }
}

test "computeScratchLayout stays compact (< 96 MiB) for a 15-second clip" {
    const p: gguf_mod.HyperParams = .{
        .vocab_size = 16384,
        .enc_layers = 24,
        .enc_d_model = 768,
        .enc_heads = 8,
        .enc_head_dim = 96,
        .enc_ffn_dim = 2304,
        .enc_conv_kernel = 9,
        .subsampling_factor = 8,
        .subsampling_channels = 256,
        .enc_rms_eps = 2.44140625e-10,
        .enc_rope_theta = 10000.0,
        .ff_residual_scale = 0.5,
        .enc_qk_norm = true,
        .dec_layers = 4,
        .dec_d_model = 1024,
        .dec_heads = 8,
        .dec_kv_heads = 4,
        .dec_head_dim = 128,
        .dec_ffn_dim = 3072,
        .dec_max_ctx = 4096,
        .dec_rms_eps = 2.44140625e-10,
        .dec_rope_theta = 10000.0,
        .dec_start_token_id = 13764,
        .dec_max_length = 512,
        .residual_stream_scale = 64.0,
        .mel_cfg = .{},
        .bos_token_id = 4,
        .eos_token_id = 3,
        .pad_token_id = 2,
        .unk_token_id = 0,
    };
    // 15 s clip @ 16 kHz / 160 hop = 1501 mel frames -> 188 encoder frames.
    const lay = computeScratchLayout(p, 1501);
    try std.testing.expect(lay.total_bytes > 0);
    try std.testing.expect(lay.total_bytes < 96 * 1024 * 1024);
}
