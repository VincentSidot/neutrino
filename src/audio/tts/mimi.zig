//! Pure-Zig CUDA Driver API streaming **Kyutai Mimi** audio decoder (`#74`).
//!
//! Decodes one VoXtream3 latent frame (`sem_code: u32`, `acoustic_latent: [256]f32`)
//! into `1920` mono float32 PCM samples at `24 kHz` (`80 ms`) using the exact
//! streaming semantics of Moshi's `MimiModel`:
//!   1. `rvq_first.decode(sem_code) + rvq_rest.output_proj(acoustic_latent * latent_scale)` -> `[512, 1]`
//!   2. `upsample` depthwise `StreamingConvTranspose1d(512, k=4, s=2, g=512)` -> `[512, 2]`
//!   3. `decoder_transformer` 8L GPT-NeoX (`d=512, 8H, d_head=64, ff=2048, ctx=250`, interleaved RoPE, erf GELU, LayerScale) -> `[512, 2]`
//!   4. `SEANet` causal Conv1D / ConvTranspose1D (`8x -> 6x -> 5x -> 4x`) -> `[1, 1920]` PCM.
//!
//! All decoder weights (~55 MiB packed: Q8_0 8L transformer + FP16 coalesced
//! SEANet convs + F32 norms/biases/LayerScales) are packed into a single
//! contiguous buffer staged lazily in page-locked host RAM and DMA'd to GPU
//! alongside VoXtream3 under `VramArbiter` control (**0 MiB VRAM when evicted**).

const std = @import("std");
const cuda = @import("cuda");
const safetensors = @import("safetensors.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = safetensors.SafetensorsFile;

/// Number of PCM samples emitted per 12.5 Hz Mimi frame at 24 kHz (`80 ms`).
pub const frame_samples: usize = 1920;
/// Mimi latent dimension (`256`).
pub const latent_dim: usize = 256;
/// Mimi embedding / transformer dimension (`512`).
pub const embed_dim: usize = 512;
/// Mimi decoder transformer layer count (`8`).
pub const num_tr_layers: usize = 8;
/// Mimi decoder transformer head count (`8`).
pub const num_tr_heads: usize = 8;
/// Mimi decoder transformer per-head dimension (`64`).
pub const tr_head_dim: usize = 64;
/// Mimi decoder transformer FFN hidden width (`2048`).
pub const tr_ff_dim: usize = 2048;
/// Sliding causal attention context of Mimi's decoder transformer (`250` 25 Hz frames = 10 s).
pub const tr_context: u32 = 250;
/// KV cache capacity in 25 Hz frames (`512`, compacts keeping the last `tr_context = 250` frames).
pub const tr_max_seq: u32 = 512;

/// Optional intermediate tensor capture buffers for bit-level parity testing.
pub const FrameTrace = struct {
    emb: ?[]f32 = null, // [512]
    up: ?[]f32 = null, // [512 * 2]
    tr: ?[]f32 = null, // [512 * 2]
};

/// Errors returned while loading or running `MimiDecoder`.
pub const Error = error{
    InvalidMimiWeights,
    OutOfMemory,
} || cuda.Error || safetensors.Error;

/// Function handles borrowed from the loaded `kernels_tts.cubin` CUDA module.
pub const KernelFns = struct {
    prep_conv_in: cuda.Function,
    causal_conv1d_fp16: cuda.Function,
    streaming_convtr: cuda.Function,
    streaming_convtr_fp16: cuda.Function,
    elu: cuda.Function,
    gelu_erf: cuda.Function,
    add_scale: cuda.Function,
    layer_norm: cuda.Function,
    rope_interleaved: cuda.Function,
    split_qkv: cuda.Function,
    gqa_batched: cuda.Function,
    matmul_f32: cuda.Function,
    matmul_q80_dp4a: cuda.Function,
    transpose_2d: cuda.Function,
};

const TrLayerOffsets = struct {
    norm1_w: u64,
    norm1_b: u64,
    in_proj_w: u64,
    out_proj_w: u64,
    ls1: u64,
    norm2_w: u64,
    norm2_b: u64,
    lin1_w: u64,
    lin2_w: u64,
    ls2: u64,
};

const ConvOffsets = struct {
    w: u64,
    b: u64,
};

const ResBlockOffsets = struct {
    c1: ConvOffsets,
    c2: ConvOffsets,
};

const PackedLayout = struct {
    rvq_first_out_w: u64,
    rvq_rest_out_w: u64,
    upsample_w: u64,
    tr: [num_tr_layers]TrLayerOffsets,
    dec0: ConvOffsets,
    dec2: ConvOffsets,
    dec3: ResBlockOffsets,
    dec5: ConvOffsets,
    dec6: ResBlockOffsets,
    dec8: ConvOffsets,
    dec9: ResBlockOffsets,
    dec11: ConvOffsets,
    dec12: ResBlockOffsets,
    dec14: ConvOffsets,
    total_bytes: u64,
};

/// Streaming GPU Mimi decoder managed by `Voxtream3Tts`.
pub const MimiDecoder = struct {
    gpa: Allocator,
    io: std.Io,
    sf: SafetensorsFile,
    layout: PackedLayout,
    /// Precomputed normalized semantic codebook `[2048 * 256]` f32 on host (`embedding_sum / max(usage, 1e-5)`).
    rvq_first_codebook: []f32,
    /// L2 norm of `rvq_rest.vq.layers.0` embedding (used to compute `mimi_latent_scale`).
    rvq_rest_layer0_norm: f64,

    /// Lazily populated pinned-host mirror of packed F32 decoder weights (`layout.total_bytes`).
    pinned_weights: ?cuda.memory.HostBuffer = null,
    /// GPU resident packed decoder weights (`null` when evicted).
    gpu_weights: ?DevicePtr = null,
    /// GPU resident streaming state + scratch buffer (`null` when evicted).
    gpu_state: ?DevicePtr = null,
    state_bytes: u64 = 0,
    /// Current 25 Hz position in `decoder_transformer` KV cache.
    tr_pos: u32 = 0,
    /// Current ping-pong index (`0` or `1`) for streaming state buffers.
    pp: u1 = 0,
    /// Optional non-blocking CUDA stream shared with `Voxtream3Tts` (`#79`).
    stream: ?cuda.Stream = null,
    /// Cached executable CUDA Graphs for the two streaming ping-pong phases (`pp = 0, 1`).
    graph_exec: [2]?cuda.GraphExec = .{ null, null },
    /// Enable CUDA Graph capture/replay for 1-frame streaming decode (when `stream != null`).
    use_cuda_graphs: bool = true,

    /// Opens `mimi_path` (`tokenizer-e351c8d8-checkpoint125.safetensors`), validates all
    /// decoder tensors, and precomputes `rvq_first` codebook (**0 MiB GPU VRAM**).
    pub fn open(gpa: Allocator, io: std.Io, mimi_path: []const u8) Error!MimiDecoder {
        var sf = try SafetensorsFile.open(gpa, io, mimi_path);
        errdefer sf.deinit();

        const layout = try computeLayout(&sf);

        // Precompute rvq_first codebook: embedding_sum / max(cluster_usage, 1e-5).
        const emb_sum = try sf.readTensorF32(gpa, io, "quantizer.rvq_first.vq.layers.0._codebook.embedding_sum");
        defer gpa.free(emb_sum);
        const usage = try sf.readTensorF32(gpa, io, "quantizer.rvq_first.vq.layers.0._codebook.cluster_usage");
        defer gpa.free(usage);
        if (emb_sum.len != 2048 * latent_dim or usage.len != 2048) return error.InvalidMimiWeights;

        const cb = try gpa.alloc(f32, emb_sum.len);
        errdefer gpa.free(cb);
        for (0..2048) |code| {
            const denom = @max(usage[code], 1.0e-5);
            const inv = 1.0 / denom;
            for (0..latent_dim) |d| {
                cb[code * latent_dim + d] = emb_sum[code * latent_dim + d] * inv;
            }
        }

        // Compute L2 norm of rvq_rest layer 0 codebook to match VoXtream3's `mimi_latent_scale`.
        const rest_sum = try sf.readTensorF32(gpa, io, "quantizer.rvq_rest.vq.layers.0._codebook.embedding_sum");
        defer gpa.free(rest_sum);
        const rest_usage = try sf.readTensorF32(gpa, io, "quantizer.rvq_rest.vq.layers.0._codebook.cluster_usage");
        defer gpa.free(rest_usage);
        if (rest_sum.len != 2048 * latent_dim or rest_usage.len != 2048) return error.InvalidMimiWeights;
        var norm_sq: f64 = 0.0;
        for (0..2048) |code| {
            const inv: f64 = 1.0 / @as(f64, @max(rest_usage[code], 1.0e-5));
            for (0..latent_dim) |d| {
                const v = @as(f64, rest_sum[code * latent_dim + d]) * inv;
                norm_sq += v * v;
            }
        }

        return .{
            .gpa = gpa,
            .io = io,
            .sf = sf,
            .layout = layout,
            .rvq_first_codebook = cb,
            .rvq_rest_layer0_norm = @sqrt(norm_sq),
        };
    }

    /// Releases all GPU and host resources owned by the Mimi decoder.
    pub fn deinit(self: *MimiDecoder) void {
        self.evictFromGpu();
        if (self.pinned_weights) |hb| {
            cuda.memory.freeHost(hb) catch |err| std.log.warn("mimi freeHost failed: {t}", .{err});
            self.pinned_weights = null;
        }
        self.gpa.free(self.rvq_first_codebook);
        self.sf.deinit();
        self.* = undefined;
    }

    /// Estimated total GPU bytes needed when resident (weights + streaming state + scratch).
    pub fn requiredVramBytes(self: *const MimiDecoder) u64 {
        return self.layout.total_bytes + stateTotalBytes();
    }

    /// Ensures packed Mimi weights and streaming buffers are resident on GPU.
    pub fn ensureOnGpu(self: *MimiDecoder) Error!void {
        if (self.gpu_weights != null and self.gpu_state != null) return;
        if (self.pinned_weights == null) {
            try self.stagePinnedWeights();
        }
        if (self.gpu_weights == null) {
            const dev = try cuda.memory.alloc(self.layout.total_bytes);
            errdefer cuda.memory.free(dev) catch |err| std.log.warn("mimi gpu_weights errdefer free failed: {t}", .{err});
            const pinned = self.pinned_weights.?;
            try cuda.memory.copyHtoDAsync(dev, pinned, self.stream);
            if (self.stream) |s| try s.synchronize();
            self.gpu_weights = dev;
        }
        if (self.gpu_state == null) {
            const sz = stateTotalBytes();
            const st = try cuda.memory.alloc(sz);
            errdefer cuda.memory.free(st) catch |err| std.log.warn("mimi gpu_state errdefer free failed: {t}", .{err});
            self.gpu_state = st;
            self.state_bytes = sz;
            try self.resetStreaming();
        }
    }

    /// Frees GPU weights, cached CUDA Graphs, and streaming buffers (`0 MiB` VRAM at rest).
    pub fn evictFromGpu(self: *MimiDecoder) void {
        for (&self.graph_exec) |*slot| {
            if (slot.*) |exec| {
                exec.destroy() catch |err| std.log.warn("mimi destroy graph_exec failed: {t}", .{err});
                slot.* = null;
            }
        }
        if (self.gpu_state) |p| {
            cuda.memory.free(p) catch |err| std.log.warn("mimi free gpu_state failed: {t}", .{err});
            self.gpu_state = null;
            self.state_bytes = 0;
        }
        if (self.gpu_weights) |p| {
            cuda.memory.free(p) catch |err| std.log.warn("mimi free gpu_weights failed: {t}", .{err});
            self.gpu_weights = null;
        }
        self.tr_pos = 0;
        self.pp = 0;
    }

    /// Zeros all streaming conv history, overlap-add partials, and transformer KV cache.
    pub fn resetStreaming(self: *MimiDecoder) cuda.Error!void {
        if (self.gpu_state) |st| {
            try cuda.memory.memsetD8Async(st, 0, self.state_bytes, self.stream);
        }
        self.tr_pos = 0;
        self.pp = 0;
    }

    /// Decodes one VoXtream3 frame (`sem_code` + scaled `acoustic_latent[256]`) into
    /// `out_pcm[0..1920]` mono float32 samples at 24 kHz.
    pub fn decodeFrame(
        self: *MimiDecoder,
        fns: *const KernelFns,
        sem_code: u32,
        acoustic_latent: []const f32,
        latent_scale: f32,
        out_pcm: []f32,
        trace_opt: ?*FrameTrace,
    ) Error!void {
        std.debug.assert(acoustic_latent.len == latent_dim);
        std.debug.assert(out_pcm.len == frame_samples);
        const w_base = self.gpu_weights orelse return error.InvalidMimiWeights;
        const st_base = self.gpu_state orelse return error.InvalidMimiWeights;

        const st = self.stream;

        // Compact KV cache if approaching capacity (keep last `tr_context` 25 Hz frames).
        if (self.tr_pos + 2 > tr_max_seq) {
            const sl_c = StateLayout.init(st_base);
            const keep: u32 = tr_context;
            const shift: u32 = self.tr_pos - keep;
            const layer_stride: u64 = @as(u64, tr_max_seq) * embed_dim * @sizeOf(f32);
            const keep_bytes: u64 = @as(u64, keep) * embed_dim * @sizeOf(f32);
            const src_off: u64 = @as(u64, shift) * embed_dim * @sizeOf(f32);
            for (0..num_tr_layers) |li| {
                const l_off = @as(u64, li) * layer_stride;
                try cuda.memory.copyDtoDAsync(sl_c.tr_k_cache + l_off, sl_c.tr_k_cache + l_off + src_off, keep_bytes, st);
                try cuda.memory.copyDtoDAsync(sl_c.tr_v_cache + l_off, sl_c.tr_v_cache + l_off + src_off, keep_bytes, st);
            }
            self.tr_pos = keep;
        }

        const sl = StateLayout.init(st_base);
        const cur_pp: usize = self.pp;
        const nxt_pp: usize = 1 - cur_pp;

        // 1. Prepare semantic embedding + scaled acoustic latent on host (256 floats each -> 2 KB HtoD).
        const clamped_code: usize = @min(sem_code, 2047);
        const sem_vec = self.rvq_first_codebook[clamped_code * latent_dim ..][0..latent_dim];
        var scaled_lat: [latent_dim]f32 = undefined;
        for (0..latent_dim) |d| {
            scaled_lat[d] = acoustic_latent[d] * latent_scale;
        }
        try cuda.memory.copyHtoDAsync(sl.sem_in, std.mem.sliceAsBytes(sem_vec), st);
        try cuda.memory.copyHtoDAsync(sl.lat_in, std.mem.sliceAsBytes(&scaled_lat), st);

        const can_graph = (trace_opt == null) and self.use_cuda_graphs and (st != null);
        if (can_graph) {
            const s = st.?;
            var pos_word: [1]u32 = .{self.tr_pos};
            try cuda.memory.copyHtoDAsync(sl.tr_pos_dev, std.mem.sliceAsBytes(&pos_word), st);
            if (self.graph_exec[cur_pp] == null) {
                try s.beginCapture(.thread_local);
                self.enqueueFrameOps(fns, w_base, sl, cur_pp, nxt_pp, null, true, st) catch |err| {
                    const partial = s.endCapture() catch return err;
                    partial.destroy() catch |derr| std.log.warn("mimi destroy partial graph failed: {t}", .{derr});
                    return err;
                };
                const graph = try s.endCapture();
                defer graph.destroy() catch |derr| std.log.warn("mimi destroy captured graph failed: {t}", .{derr});
                self.graph_exec[cur_pp] = try graph.instantiate(.{});
            }
            try self.graph_exec[cur_pp].?.launch(st);
        } else {
            try self.enqueueFrameOps(fns, w_base, sl, cur_pp, nxt_pp, trace_opt, false, st);
        }

        self.tr_pos += 2;
        self.pp = @intCast(nxt_pp);
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(out_pcm), sl.buf_a, st);
        if (st) |s| try s.synchronize();
    }

    fn enqueueFrameOps(
        self: *const MimiDecoder,
        fns: *const KernelFns,
        w_base: DevicePtr,
        sl: StateLayout,
        cur_pp: usize,
        nxt_pp: usize,
        trace_opt: ?*FrameTrace,
        use_dev_pos: bool,
        st: ?cuda.Stream,
    ) cuda.Error!void {
        // emb = rvq_first.output_proj(sem_in) + rvq_rest.output_proj(scaled_lat) -> [512, 1]
        try launchMatmulF32(fns.matmul_f32, sl.sem_in, w_base + self.layout.rvq_first_out_w, 0, sl.buf_a, 1, embed_dim, latent_dim, 0, st);
        try launchMatmulF32(fns.matmul_f32, sl.lat_in, w_base + self.layout.rvq_rest_out_w, 0, sl.buf_b, 1, embed_dim, latent_dim, 0, st);
        try launchAddScale(fns.add_scale, sl.buf_a, sl.buf_b, 0, embed_dim, embed_dim, 0, st);
        if (trace_opt) |tr| {
            if (tr.emb) |dst| {
                try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(dst), sl.buf_a, st);
                if (st) |s| try s.synchronize();
            }
        }

        // 2. Upsample 12.5 Hz -> 25 Hz: StreamingConvTranspose1d(512, k=4, s=2, g=512, no bias) -> [512, 2]
        try launchStreamingConvTr(
            fns.streaming_convtr,
            sl.buf_a,
            w_base + self.layout.upsample_w,
            0,
            sl.up_partial[cur_pp],
            sl.buf_b,
            sl.up_partial[nxt_pp],
            embed_dim,
            1,
            embed_dim,
            4,
            2,
            embed_dim,
            0,
            st,
        );
        if (trace_opt) |tr| {
            if (tr.up) |dst| {
                try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(dst), sl.buf_b, st);
                if (st) |s| try s.synchronize();
            }
        }

        // 3. Transpose [512, 2] -> [2, 512] for 8L decoder_transformer
        try launchTranspose2d(fns.transpose_2d, sl.buf_b, sl.tr_x, embed_dim, 2, st);

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(tr_head_dim)));
        const kv_layer_stride: u64 = @as(u64, tr_max_seq) * embed_dim * @sizeOf(f32);
        const kv_len_after: u32 = self.tr_pos + 2;
        const pos_ptr: DevicePtr = if (use_dev_pos) sl.tr_pos_dev else 0;
        const dev_u32: u32 = if (use_dev_pos) 1 else 0;

        for (0..num_tr_layers) |li| {
            const tl = self.layout.tr[li];
            const k_cache = sl.tr_k_cache + @as(u64, li) * kv_layer_stride;
            const v_cache = sl.tr_v_cache + @as(u64, li) * kv_layer_stride;

            // Pre-attention LayerNorm
            try launchLayerNorm(fns.layer_norm, sl.tr_x, w_base + tl.norm1_w, w_base + tl.norm1_b, sl.tr_norm, 2, embed_dim, 1.0e-5, st);
            // QKV projection [2, 512] -> [2, 1536] (aligned Q8_0 dp4a)
            try launchMatmulQ80Dp4a(fns.matmul_q80_dp4a, sl.tr_norm, w_base + tl.in_proj_w, 0, sl.tr_qkv, 2, embed_dim * 3, embed_dim, 0, st);
            // Split into Q[2, 512] and K/V caches at `tr_pos`
            try launchSplitQkv(fns.split_qkv, sl.tr_qkv, sl.tr_q, k_cache, v_cache, 2, embed_dim, self.tr_pos, pos_ptr, dev_u32, st);
            // Interleaved RoPE on Q and the 2 newly written K rows (in-place inside `k_cache` via `pos_flags | 2`)
            try launchRopeInterleaved(fns.rope_interleaved, sl.tr_q, 0, 1, 2, num_tr_heads, tr_head_dim, self.tr_pos, 10000.0, 0, pos_ptr, dev_u32, st);
            try launchRopeInterleaved(fns.rope_interleaved, k_cache, 0, 1, 2, num_tr_heads, tr_head_dim, self.tr_pos, 10000.0, 0, pos_ptr, dev_u32 | 2, st);
            // Sliding-window causal attention (context=250)
            try launchGqaBatched(
                fns.gqa_batched,
                sl.tr_q,
                k_cache,
                v_cache,
                sl.tr_attn_out,
                1,
                2,
                kv_len_after,
                tr_max_seq,
                self.tr_pos,
                0,
                tr_context,
                0,
                0.0,
                num_tr_heads,
                num_tr_heads,
                tr_head_dim,
                attn_scale,
                pos_ptr,
                dev_u32,
                st,
            );
            // Output projection + LayerScale 1 residual add
            try launchMatmulQ80Dp4a(fns.matmul_q80_dp4a, sl.tr_attn_out, w_base + tl.out_proj_w, 0, sl.tr_norm, 2, embed_dim, embed_dim, 0, st);
            try launchAddScale(fns.add_scale, sl.tr_x, sl.tr_norm, w_base + tl.ls1, 2 * embed_dim, embed_dim, 1, st);

            // Pre-FFN LayerNorm -> linear1 -> GELU(erf) -> linear2 + LayerScale 2 residual add
            try launchLayerNorm(fns.layer_norm, sl.tr_x, w_base + tl.norm2_w, w_base + tl.norm2_b, sl.tr_norm, 2, embed_dim, 1.0e-5, st);
            try launchMatmulQ80Dp4a(fns.matmul_q80_dp4a, sl.tr_norm, w_base + tl.lin1_w, 0, sl.tr_ff, 2, tr_ff_dim, embed_dim, 0, st);
            try launchElemwise1(fns.gelu_erf, sl.tr_ff, 2 * tr_ff_dim, st);
            try launchMatmulQ80Dp4a(fns.matmul_q80_dp4a, sl.tr_ff, w_base + tl.lin2_w, 0, sl.tr_norm, 2, embed_dim, tr_ff_dim, 0, st);
            try launchAddScale(fns.add_scale, sl.tr_x, sl.tr_norm, w_base + tl.ls2, 2 * embed_dim, embed_dim, 1, st);
        }

        // Transpose [2, 512] -> [512, 2] for SEANet
        try launchTranspose2d(fns.transpose_2d, sl.tr_x, sl.buf_a, 2, embed_dim, st);
        if (trace_opt) |tr| {
            if (tr.tr) |dst| {
                try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(dst), sl.buf_a, st);
                if (st) |s| try s.synchronize();
            }
        }

        // 4. SEANet causal decoder (`[512, 2] -> [1, 1920]`, coalesced FP16 weights + F32 accum):
        // model.0: CausalConv1d(512->1024, k=7) -> [1024, 2]
        try runStreamingConv1dFp16(fns, sl.buf_a, sl.c0_prev[cur_pp], sl.c0_prev[nxt_pp], sl.conv_cat, w_base + self.layout.dec0.w, w_base + self.layout.dec0.b, sl.buf_b, 512, 1024, 2, 7, st);
        // model.1: ELU
        try launchElemwise1(fns.elu, sl.buf_b, 1024 * 2, st);
        // model.2: ConvTranspose1d(1024->512, k=16, s=8) -> [512, 16]
        try launchStreamingConvTrFp16(fns.streaming_convtr_fp16, sl.buf_b, w_base + self.layout.dec2.w, w_base + self.layout.dec2.b, sl.ct2_partial[cur_pp], sl.buf_a, sl.ct2_partial[nxt_pp], 1024, 2, 512, 16, 8, 1, st);
        // model.3: ResBlock(512, mid=256, T=16)
        try runResBlock(fns, sl.buf_a, sl.buf_b, sl.res_mid, sl.conv_cat, sl.r3_prev[cur_pp], sl.r3_prev[nxt_pp], w_base, self.layout.dec3, 512, 256, 16, st);

        // model.4: ELU
        try launchElemwise1(fns.elu, sl.buf_a, 512 * 16, st);
        // model.5: ConvTranspose1d(512->256, k=12, s=6) -> [256, 96]
        try launchStreamingConvTrFp16(fns.streaming_convtr_fp16, sl.buf_a, w_base + self.layout.dec5.w, w_base + self.layout.dec5.b, sl.ct5_partial[cur_pp], sl.buf_b, sl.ct5_partial[nxt_pp], 512, 16, 256, 12, 6, 1, st);
        // model.6: ResBlock(256, mid=128, T=96)
        try runResBlock(fns, sl.buf_b, sl.buf_a, sl.res_mid, sl.conv_cat, sl.r6_prev[cur_pp], sl.r6_prev[nxt_pp], w_base, self.layout.dec6, 256, 128, 96, st);

        // model.7: ELU
        try launchElemwise1(fns.elu, sl.buf_b, 256 * 96, st);
        // model.8: ConvTranspose1d(256->128, k=10, s=5) -> [128, 480]
        try launchStreamingConvTrFp16(fns.streaming_convtr_fp16, sl.buf_b, w_base + self.layout.dec8.w, w_base + self.layout.dec8.b, sl.ct8_partial[cur_pp], sl.buf_a, sl.ct8_partial[nxt_pp], 256, 96, 128, 10, 5, 1, st);
        // model.9: ResBlock(128, mid=64, T=480)
        try runResBlock(fns, sl.buf_a, sl.buf_b, sl.res_mid, sl.conv_cat, sl.r9_prev[cur_pp], sl.r9_prev[nxt_pp], w_base, self.layout.dec9, 128, 64, 480, st);

        // model.10: ELU
        try launchElemwise1(fns.elu, sl.buf_a, 128 * 480, st);
        // model.11: ConvTranspose1d(128->64, k=8, s=4) -> [64, 1920]
        try launchStreamingConvTrFp16(fns.streaming_convtr_fp16, sl.buf_a, w_base + self.layout.dec11.w, w_base + self.layout.dec11.b, sl.ct11_partial[cur_pp], sl.buf_b, sl.ct11_partial[nxt_pp], 128, 480, 64, 8, 4, 1, st);
        // model.12: ResBlock(64, mid=32, T=1920)
        try runResBlock(fns, sl.buf_b, sl.buf_a, sl.res_mid, sl.conv_cat, sl.r12_prev[cur_pp], sl.r12_prev[nxt_pp], w_base, self.layout.dec12, 64, 32, 1920, st);

        // model.13: ELU
        try launchElemwise1(fns.elu, sl.buf_b, 64 * 1920, st);
        // model.14: CausalConv1d(64->1, k=3) -> [1, 1920]
        try runStreamingConv1dFp16(fns, sl.buf_b, sl.c14_prev[cur_pp], sl.c14_prev[nxt_pp], sl.conv_cat, w_base + self.layout.dec14.w, w_base + self.layout.dec14.b, sl.buf_a, 64, 1, 1920, 3, st);
    }

    fn stagePinnedWeights(self: *MimiDecoder) Error!void {
        const hb = try cuda.memory.allocHost(self.layout.total_bytes);
        errdefer cuda.memory.freeHost(hb) catch |err| std.log.warn("mimi stagePinnedWeights freeHost failed: {t}", .{err});
        const dst = hb;

        try self.copyTensorInto(dst, self.layout.rvq_first_out_w, "quantizer.rvq_first.output_proj.weight");
        try self.copyTensorInto(dst, self.layout.rvq_rest_out_w, "quantizer.rvq_rest.output_proj.weight");
        try self.copyTensorInto(dst, self.layout.upsample_w, "upsample.convtr.convtr.convtr.weight");

        var nbuf: [128]u8 = undefined;
        for (0..num_tr_layers) |li| {
            const tl = self.layout.tr[li];
            try self.copyTensorInto(dst, tl.norm1_w, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.norm1.weight", .{li}));
            try self.copyTensorInto(dst, tl.norm1_b, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.norm1.bias", .{li}));
            try self.copyTensorQ80Into(dst, tl.in_proj_w, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.self_attn.in_proj_weight", .{li}));
            try self.copyTensorQ80Into(dst, tl.out_proj_w, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.self_attn.out_proj.weight", .{li}));
            try self.copyTensorInto(dst, tl.ls1, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.layer_scale_1.scale", .{li}));
            try self.copyTensorInto(dst, tl.norm2_w, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.norm2.weight", .{li}));
            try self.copyTensorInto(dst, tl.norm2_b, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.norm2.bias", .{li}));
            try self.copyTensorQ80Into(dst, tl.lin1_w, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.linear1.weight", .{li}));
            try self.copyTensorQ80Into(dst, tl.lin2_w, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.linear2.weight", .{li}));
            try self.copyTensorInto(dst, tl.ls2, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.layer_scale_2.scale", .{li}));
        }

        try self.copyConvFp16Into(dst, self.layout.dec0, "decoder.model.0.conv.conv");
        try self.copyConvTrFp16Into(dst, self.layout.dec2, "decoder.model.2.convtr.convtr");
        try self.copyResFp16Into(dst, self.layout.dec3, "decoder.model.3");
        try self.copyConvTrFp16Into(dst, self.layout.dec5, "decoder.model.5.convtr.convtr");
        try self.copyResFp16Into(dst, self.layout.dec6, "decoder.model.6");
        try self.copyConvTrFp16Into(dst, self.layout.dec8, "decoder.model.8.convtr.convtr");
        try self.copyResFp16Into(dst, self.layout.dec9, "decoder.model.9");
        try self.copyConvTrFp16Into(dst, self.layout.dec11, "decoder.model.11.convtr.convtr");
        try self.copyResFp16Into(dst, self.layout.dec12, "decoder.model.12");
        try self.copyConvFp16Into(dst, self.layout.dec14, "decoder.model.14.conv.conv");

        self.pinned_weights = hb;
    }

    fn copyTensorInto(self: *const MimiDecoder, dst: []u8, offset: u64, name: []const u8) Error!void {
        const vals = try self.sf.readTensorF32(self.gpa, self.io, name);
        defer self.gpa.free(vals);
        const bytes = std.mem.sliceAsBytes(vals);
        const off: usize = @intCast(offset);
        @memcpy(dst[off .. off + bytes.len], bytes);
    }

    /// Quantizes a 2D `[n_cols, k_dim]` F32 weight tensor into aligned split-row `Q8_0`:
    /// each row stores `k_dim` signed `i8` quants followed by `k_dim / 32` `f16` block scales.
    fn copyTensorQ80Into(self: *const MimiDecoder, dst: []u8, offset: u64, name: []const u8) Error!void {
        const info = try self.sf.get(name);
        if (info.ndim != 2 or (info.shape[1] % 32) != 0) return error.InvalidMimiWeights;
        const n_cols: usize = @intCast(info.shape[0]);
        const k_dim: usize = @intCast(info.shape[1]);
        const n_blocks: usize = k_dim / 32;
        const row_bytes: usize = k_dim + n_blocks * 2;

        const vals = try self.sf.readTensorF32(self.gpa, self.io, name);
        defer self.gpa.free(vals);

        const base: usize = @intCast(offset);
        for (0..n_cols) |r| {
            const src_row = vals[r * k_dim ..][0..k_dim];
            const dst_row = dst[base + r * row_bytes ..][0..row_bytes];
            for (0..n_blocks) |blk| {
                const src_blk = src_row[blk * 32 ..][0..32];
                var amax: f32 = 0.0;
                for (src_blk) |v| amax = @max(amax, @abs(v));
                const scale_f32: f32 = amax / 127.0;
                const scale_f16: f16 = @floatCast(scale_f32);
                const eff_scale: f32 = @floatCast(scale_f16);
                const inv: f32 = if (eff_scale > 0.0) 1.0 / eff_scale else 0.0;
                for (0..32) |j| {
                    const scaled = src_blk[j] * inv;
                    const rounded = @round(scaled);
                    const clamped: i32 = @intFromFloat(std.math.clamp(rounded, -127.0, 127.0));
                    dst_row[blk * 32 + j] = @bitCast(@as(i8, @intCast(clamped)));
                }
                const s_bits: u16 = @bitCast(scale_f16);
                std.mem.writeInt(u16, dst_row[k_dim + blk * 2 ..][0..2], s_bits, .little);
            }
        }
    }

    /// Packs Conv1D `[c_out, c_in, k_size]` F32 weights into coalesced FP16 `[c_out, k_size, c_in]`.
    fn copyConvWeightFp16Into(self: *const MimiDecoder, dst: []u8, offset: u64, name: []const u8) Error!void {
        const info = try self.sf.get(name);
        if (info.ndim != 3) return error.InvalidMimiWeights;
        const c_out: usize = @intCast(info.shape[0]);
        const c_in: usize = @intCast(info.shape[1]);
        const k_size: usize = @intCast(info.shape[2]);

        const vals = try self.sf.readTensorF32(self.gpa, self.io, name);
        defer self.gpa.free(vals);
        const base: usize = @intCast(offset);
        for (0..c_out) |oc| {
            for (0..c_in) |ic| {
                for (0..k_size) |k| {
                    const src_idx = (oc * c_in + ic) * k_size + k;
                    const dst_idx = (oc * k_size + k) * c_in + ic;
                    const h_bits: u16 = @bitCast(@as(f16, @floatCast(vals[src_idx])));
                    std.mem.writeInt(u16, dst[base + dst_idx * 2 ..][0..2], h_bits, .little);
                }
            }
        }
    }

    /// Packs ConvTranspose1D `[c_in, c_out, k_size]` F32 weights into coalesced FP16 `[c_out, k_size, c_in]`.
    fn copyConvTrWeightFp16Into(self: *const MimiDecoder, dst: []u8, offset: u64, name: []const u8) Error!void {
        const info = try self.sf.get(name);
        if (info.ndim != 3) return error.InvalidMimiWeights;
        const c_in: usize = @intCast(info.shape[0]);
        const c_out: usize = @intCast(info.shape[1]);
        const k_size: usize = @intCast(info.shape[2]);

        const vals = try self.sf.readTensorF32(self.gpa, self.io, name);
        defer self.gpa.free(vals);
        const base: usize = @intCast(offset);
        for (0..c_in) |ic| {
            for (0..c_out) |oc| {
                for (0..k_size) |k| {
                    const src_idx = (ic * c_out + oc) * k_size + k;
                    const dst_idx = (oc * k_size + k) * c_in + ic;
                    const h_bits: u16 = @bitCast(@as(f16, @floatCast(vals[src_idx])));
                    std.mem.writeInt(u16, dst[base + dst_idx * 2 ..][0..2], h_bits, .little);
                }
            }
        }
    }

    fn copyConvFp16Into(self: *const MimiDecoder, dst: []u8, c: ConvOffsets, prefix: []const u8) Error!void {
        var nbuf: [128]u8 = undefined;
        try self.copyConvWeightFp16Into(dst, c.w, try fmtName(&nbuf, "{s}.weight", .{prefix}));
        try self.copyTensorInto(dst, c.b, try fmtName(&nbuf, "{s}.bias", .{prefix}));
    }

    fn copyConvTrFp16Into(self: *const MimiDecoder, dst: []u8, c: ConvOffsets, prefix: []const u8) Error!void {
        var nbuf: [128]u8 = undefined;
        try self.copyConvTrWeightFp16Into(dst, c.w, try fmtName(&nbuf, "{s}.weight", .{prefix}));
        try self.copyTensorInto(dst, c.b, try fmtName(&nbuf, "{s}.bias", .{prefix}));
    }

    fn copyResFp16Into(self: *const MimiDecoder, dst: []u8, r: ResBlockOffsets, prefix: []const u8) Error!void {
        var nbuf: [128]u8 = undefined;
        try self.copyConvWeightFp16Into(dst, r.c1.w, try fmtName(&nbuf, "{s}.block.1.conv.conv.weight", .{prefix}));
        try self.copyTensorInto(dst, r.c1.b, try fmtName(&nbuf, "{s}.block.1.conv.conv.bias", .{prefix}));
        try self.copyConvWeightFp16Into(dst, r.c2.w, try fmtName(&nbuf, "{s}.block.3.conv.conv.weight", .{prefix}));
        try self.copyTensorInto(dst, r.c2.b, try fmtName(&nbuf, "{s}.block.3.conv.conv.bias", .{prefix}));
    }
};

fn fmtName(buf: *[128]u8, comptime fmt: []const u8, args: anytype) Error![]const u8 {
    return std.mem.print(buf, fmt, args) catch return error.InvalidMimiWeights;
}

fn align256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

fn allocOffset(cursor: *u64, sf: *const SafetensorsFile, name: []const u8) Error!u64 {
    const info = try sf.get(name);
    const off = align256(cursor.*);
    cursor.* = off + info.numel() * @sizeOf(f32);
    return off;
}

fn allocOffsetFp16(cursor: *u64, sf: *const SafetensorsFile, name: []const u8) Error!u64 {
    const info = try sf.get(name);
    const off = align256(cursor.*);
    cursor.* = off + info.numel() * @sizeOf(u16);
    return off;
}

fn allocOffsetQ80(cursor: *u64, sf: *const SafetensorsFile, name: []const u8) Error!u64 {
    const info = try sf.get(name);
    if (info.ndim != 2 or (info.shape[1] % 32) != 0) return error.InvalidMimiWeights;
    const n_cols = info.shape[0];
    const k_dim = info.shape[1];
    const row_bytes = k_dim + (k_dim / 32) * 2;
    const off = align256(cursor.*);
    cursor.* = off + n_cols * row_bytes;
    return off;
}

fn computeLayout(sf: *const SafetensorsFile) Error!PackedLayout {
    var cursor: u64 = 0;
    var l: PackedLayout = undefined;
    l.rvq_first_out_w = try allocOffset(&cursor, sf, "quantizer.rvq_first.output_proj.weight");
    l.rvq_rest_out_w = try allocOffset(&cursor, sf, "quantizer.rvq_rest.output_proj.weight");
    l.upsample_w = try allocOffset(&cursor, sf, "upsample.convtr.convtr.convtr.weight");

    var nbuf: [128]u8 = undefined;
    for (0..num_tr_layers) |li| {
        l.tr[li] = .{
            .norm1_w = try allocOffset(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.norm1.weight", .{li})),
            .norm1_b = try allocOffset(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.norm1.bias", .{li})),
            .in_proj_w = try allocOffsetQ80(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.self_attn.in_proj_weight", .{li})),
            .out_proj_w = try allocOffsetQ80(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.self_attn.out_proj.weight", .{li})),
            .ls1 = try allocOffset(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.layer_scale_1.scale", .{li})),
            .norm2_w = try allocOffset(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.norm2.weight", .{li})),
            .norm2_b = try allocOffset(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.norm2.bias", .{li})),
            .lin1_w = try allocOffsetQ80(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.linear1.weight", .{li})),
            .lin2_w = try allocOffsetQ80(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.linear2.weight", .{li})),
            .ls2 = try allocOffset(&cursor, sf, try fmtName(&nbuf, "decoder_transformer.transformer.layers.{d}.layer_scale_2.scale", .{li})),
        };
    }

    l.dec0 = .{
        .w = try allocOffsetFp16(&cursor, sf, "decoder.model.0.conv.conv.weight"),
        .b = try allocOffset(&cursor, sf, "decoder.model.0.conv.conv.bias"),
    };
    l.dec2 = .{
        .w = try allocOffsetFp16(&cursor, sf, "decoder.model.2.convtr.convtr.weight"),
        .b = try allocOffset(&cursor, sf, "decoder.model.2.convtr.convtr.bias"),
    };
    l.dec3 = try allocResOffsets(&cursor, sf, "decoder.model.3");
    l.dec5 = .{
        .w = try allocOffsetFp16(&cursor, sf, "decoder.model.5.convtr.convtr.weight"),
        .b = try allocOffset(&cursor, sf, "decoder.model.5.convtr.convtr.bias"),
    };
    l.dec6 = try allocResOffsets(&cursor, sf, "decoder.model.6");
    l.dec8 = .{
        .w = try allocOffsetFp16(&cursor, sf, "decoder.model.8.convtr.convtr.weight"),
        .b = try allocOffset(&cursor, sf, "decoder.model.8.convtr.convtr.bias"),
    };
    l.dec9 = try allocResOffsets(&cursor, sf, "decoder.model.9");
    l.dec11 = .{
        .w = try allocOffsetFp16(&cursor, sf, "decoder.model.11.convtr.convtr.weight"),
        .b = try allocOffset(&cursor, sf, "decoder.model.11.convtr.convtr.bias"),
    };
    l.dec12 = try allocResOffsets(&cursor, sf, "decoder.model.12");
    l.dec14 = .{
        .w = try allocOffsetFp16(&cursor, sf, "decoder.model.14.conv.conv.weight"),
        .b = try allocOffset(&cursor, sf, "decoder.model.14.conv.conv.bias"),
    };
    l.total_bytes = align256(cursor);
    return l;
}

fn allocResOffsets(cursor: *u64, sf: *const SafetensorsFile, prefix: []const u8) Error!ResBlockOffsets {
    var nbuf: [128]u8 = undefined;
    return .{
        .c1 = .{
            .w = try allocOffsetFp16(cursor, sf, try fmtName(&nbuf, "{s}.block.1.conv.conv.weight", .{prefix})),
            .b = try allocOffset(cursor, sf, try fmtName(&nbuf, "{s}.block.1.conv.conv.bias", .{prefix})),
        },
        .c2 = .{
            .w = try allocOffsetFp16(cursor, sf, try fmtName(&nbuf, "{s}.block.3.conv.conv.weight", .{prefix})),
            .b = try allocOffset(cursor, sf, try fmtName(&nbuf, "{s}.block.3.conv.conv.bias", .{prefix})),
        },
    };
}

const StateLayout = struct {
    sem_in: DevicePtr,
    lat_in: DevicePtr,
    buf_a: DevicePtr, // max [64 * 1920] = 122880 f32
    buf_b: DevicePtr, // max [64 * 1920] = 122880 f32
    res_mid: DevicePtr, // max [32 * 1920] = 61440 f32
    conv_cat: DevicePtr, // max [64 * 1922] = 123008 f32
    tr_x: DevicePtr, // [2 * 512]
    tr_norm: DevicePtr, // [2 * 512]
    tr_qkv: DevicePtr, // [2 * 1536]
    tr_q: DevicePtr, // [2 * 512]
    tr_attn_out: DevicePtr, // [2 * 512]
    tr_ff: DevicePtr, // [2 * 2048]
    tr_k_cache: DevicePtr, // [8 * tr_max_seq * 512]
    tr_v_cache: DevicePtr, // [8 * tr_max_seq * 512]
    // Ping-pong streaming states
    up_partial: [2]DevicePtr, // [512 * 2]
    c0_prev: [2]DevicePtr, // [512 * 6]
    ct2_partial: [2]DevicePtr, // [512 * 8]
    r3_prev: [2]DevicePtr, // [512 * 2]
    ct5_partial: [2]DevicePtr, // [256 * 6]
    r6_prev: [2]DevicePtr, // [256 * 2]
    ct8_partial: [2]DevicePtr, // [128 * 5]
    r9_prev: [2]DevicePtr, // [128 * 2]
    ct11_partial: [2]DevicePtr, // [64 * 4]
    r12_prev: [2]DevicePtr, // [64 * 2]
    c14_prev: [2]DevicePtr, // [64 * 2]
    tr_pos_dev: DevicePtr, // [4] u32 (device-side `tr_pos` for CUDA Graph replay)
    total_bytes: u64,

    fn nextPtr(cursor: *u64, base: DevicePtr, elems: u64) DevicePtr {
        const off = align256(cursor.*);
        cursor.* = off + elems * @sizeOf(f32);
        return base + off;
    }

    fn nextPair(cursor: *u64, base: DevicePtr, elems: u64) [2]DevicePtr {
        return .{ nextPtr(cursor, base, elems), nextPtr(cursor, base, elems) };
    }

    fn init(base: DevicePtr) StateLayout {
        var cur: u64 = 0;
        var s: StateLayout = undefined;
        s.sem_in = nextPtr(&cur, base, latent_dim);
        s.lat_in = nextPtr(&cur, base, latent_dim);
        s.buf_a = nextPtr(&cur, base, 64 * 1920);
        s.buf_b = nextPtr(&cur, base, 64 * 1920);
        s.res_mid = nextPtr(&cur, base, 32 * 1920);
        s.conv_cat = nextPtr(&cur, base, 64 * 1922);
        s.tr_x = nextPtr(&cur, base, 2 * embed_dim);
        s.tr_norm = nextPtr(&cur, base, 2 * embed_dim);
        s.tr_qkv = nextPtr(&cur, base, 2 * embed_dim * 3);
        s.tr_q = nextPtr(&cur, base, 2 * embed_dim);
        s.tr_attn_out = nextPtr(&cur, base, 2 * embed_dim);
        s.tr_ff = nextPtr(&cur, base, 2 * tr_ff_dim);
        const kv_elems: u64 = @as(u64, num_tr_layers) * @as(u64, tr_max_seq) * embed_dim;
        s.tr_k_cache = nextPtr(&cur, base, kv_elems);
        s.tr_v_cache = nextPtr(&cur, base, kv_elems);
        s.up_partial = nextPair(&cur, base, 512 * 2);
        s.c0_prev = nextPair(&cur, base, 512 * 6);
        s.ct2_partial = nextPair(&cur, base, 512 * 8);
        s.r3_prev = nextPair(&cur, base, 512 * 2);
        s.ct5_partial = nextPair(&cur, base, 256 * 6);
        s.r6_prev = nextPair(&cur, base, 256 * 2);
        s.ct8_partial = nextPair(&cur, base, 128 * 5);
        s.r9_prev = nextPair(&cur, base, 128 * 2);
        s.ct11_partial = nextPair(&cur, base, 64 * 4);
        s.r12_prev = nextPair(&cur, base, 64 * 2);
        s.c14_prev = nextPair(&cur, base, 64 * 2);
        s.tr_pos_dev = nextPtr(&cur, base, 4);
        s.total_bytes = align256(cur);
        return s;
    }
};

fn stateTotalBytes() u64 {
    return StateLayout.init(0).total_bytes;
}

fn runStreamingConv1dFp16(
    fns: *const KernelFns,
    inp: DevicePtr,
    prev_in: DevicePtr,
    prev_out: DevicePtr,
    cat_buf: DevicePtr,
    w: DevicePtr,
    bias: DevicePtr,
    out: DevicePtr,
    c_in: u32,
    c_out: u32,
    t_len: u32,
    k_size: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const tp: u32 = k_size - 1;
    if (tp > 0) {
        const total = c_in * (tp + t_len);
        const grid = (total + 255) / 256;
        var a_s = prev_in;
        var a_i = inp;
        var a_c = cat_buf;
        var a_n = prev_out;
        var a_cd = c_in;
        var a_tp = tp;
        var a_tl = t_len;
        var params = [_]?*anyopaque{ &a_s, &a_i, &a_c, &a_n, &a_cd, &a_tp, &a_tl };
        try cuda.launchRaw(fns.prep_conv_in, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
    }
    const conv_in = if (tp > 0) cat_buf else inp;
    const t_in: u32 = t_len + tp;
    const gx: u32 = if (c_out == 1) (t_len + 63) / 64 else (c_out + 3) / 4;
    const gy: u32 = if (c_out == 1) 1 else (t_len + 3) / 4;
    const bx: u32 = if (c_out == 1) 64 else 128;
    var b_i = conv_in;
    var b_w = w;
    var b_b = bias;
    var b_o = out;
    var b_ci = c_in;
    var b_ti = t_in;
    var b_co = c_out;
    var b_to = t_len;
    var b_k = k_size;
    var b_hb: u32 = 1;
    var params = [_]?*anyopaque{ &b_i, &b_w, &b_b, &b_o, &b_ci, &b_ti, &b_co, &b_to, &b_k, &b_hb };
    try cuda.launchRaw(fns.causal_conv1d_fp16, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = bx }, .stream = stream }, &params);
}

fn runResBlock(
    fns: *const KernelFns,
    x_inout: DevicePtr,
    tmp_buf: DevicePtr,
    mid_buf: DevicePtr,
    cat_buf: DevicePtr,
    prev_in: DevicePtr,
    prev_out: DevicePtr,
    w_base: DevicePtr,
    rb: ResBlockOffsets,
    channels: u32,
    mid_channels: u32,
    t_len: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const n_elems = channels * t_len;
    // Copy x -> tmp_buf for ELU so residual `x_inout` stays intact.
    try cuda.memory.copyDtoDAsync(tmp_buf, x_inout, @as(u64, n_elems) * @sizeOf(f32), stream);
    try launchElemwise1(fns.elu, tmp_buf, n_elems, stream);
    try runStreamingConv1dFp16(fns, tmp_buf, prev_in, prev_out, cat_buf, w_base + rb.c1.w, w_base + rb.c1.b, mid_buf, channels, mid_channels, t_len, 3, stream);
    try launchElemwise1(fns.elu, mid_buf, mid_channels * t_len, stream);
    // Pointwise k=1 conv (`tp=0`, no history state).
    try runStreamingConv1dFp16(fns, mid_buf, 0, 0, 0, w_base + rb.c2.w, w_base + rb.c2.b, tmp_buf, mid_channels, channels, t_len, 1, stream);
    try launchAddScale(fns.add_scale, x_inout, tmp_buf, 0, n_elems, channels, 0, stream);
}

fn launchStreamingConvTrFp16(
    func: cuda.Function,
    inp: DevicePtr,
    w: DevicePtr,
    bias: DevicePtr,
    partial_in: DevicePtr,
    out: DevicePtr,
    partial_out: DevicePtr,
    c_in: u32,
    t_in: u32,
    c_out: u32,
    k_size: u32,
    stride: u32,
    has_bias: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const t_full = t_in * stride + (k_size - stride);
    const n_blks = (t_full + stride - 1) / stride;
    const gx = (c_out + 3) / 4;
    const gz = (n_blks + 3) / 4;
    var a_i = inp;
    var a_w = w;
    var a_b = bias;
    var a_pi = partial_in;
    var a_o = out;
    var a_po = partial_out;
    var a_ci = c_in;
    var a_ti = t_in;
    var a_co = c_out;
    var a_k = k_size;
    var a_s = stride;
    var a_hb = has_bias;
    var params = [_]?*anyopaque{ &a_i, &a_w, &a_b, &a_pi, &a_o, &a_po, &a_ci, &a_ti, &a_co, &a_k, &a_s, &a_hb };
    try cuda.launchRaw(func, .{ .grid = .{ .x = gx, .y = stride, .z = gz }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

fn launchStreamingConvTr(
    func: cuda.Function,
    inp: DevicePtr,
    w: DevicePtr,
    bias: DevicePtr,
    partial_in: DevicePtr,
    out: DevicePtr,
    partial_out: DevicePtr,
    c_in: u32,
    t_in: u32,
    c_out: u32,
    k_size: u32,
    stride: u32,
    groups: u32,
    has_bias: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const t_full = t_in * stride + (k_size - stride);
    const total = c_out * t_full;
    const grid = (total + 255) / 256;
    var a_i = inp;
    var a_w = w;
    var a_b = bias;
    var a_pi = partial_in;
    var a_o = out;
    var a_po = partial_out;
    var a_ci = c_in;
    var a_ti = t_in;
    var a_co = c_out;
    var a_k = k_size;
    var a_s = stride;
    var a_g = groups;
    var a_hb = has_bias;
    var params = [_]?*anyopaque{ &a_i, &a_w, &a_b, &a_pi, &a_o, &a_po, &a_ci, &a_ti, &a_co, &a_k, &a_s, &a_g, &a_hb };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

fn launchElemwise1(func: cuda.Function, buf: DevicePtr, n_elems: u32, stream: ?cuda.Stream) cuda.Error!void {
    const grid = (n_elems + 255) / 256;
    var a_b = buf;
    var a_n = n_elems;
    var params = [_]?*anyopaque{ &a_b, &a_n };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

fn launchAddScale(
    func: cuda.Function,
    dst: DevicePtr,
    src: DevicePtr,
    scale: DevicePtr,
    n_elems: u32,
    stride: u32,
    has_scale: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const grid = (n_elems + 255) / 256;
    var a_d = dst;
    var a_s = src;
    var a_sc = scale;
    var a_n = n_elems;
    var a_st = stride;
    var a_hs = has_scale;
    var params = [_]?*anyopaque{ &a_d, &a_s, &a_sc, &a_n, &a_st, &a_hs };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

fn launchLayerNorm(
    func: cuda.Function,
    inp: DevicePtr,
    w: DevicePtr,
    b: DevicePtr,
    out: DevicePtr,
    rows: u32,
    d_model: u32,
    eps: f32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    var a_i = inp;
    var a_w = w;
    var a_b = b;
    var a_o = out;
    var a_d = d_model;
    var a_e = eps;
    var params = [_]?*anyopaque{ &a_i, &a_w, &a_b, &a_o, &a_d, &a_e };
    try cuda.launchRaw(func, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

fn launchRopeInterleaved(
    func: cuda.Function,
    buf: DevicePtr,
    rope_freqs: DevicePtr,
    batch_size: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    pos_start: u32,
    rope_theta: f32,
    use_freqs_table: u32,
    pos_ptr: DevicePtr,
    pos_flags: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    var a_b = buf;
    var a_rf = rope_freqs;
    var a_sl = seq_len;
    var a_nh = n_heads;
    var a_hd = head_dim;
    var a_ps = pos_start;
    var a_th = rope_theta;
    var a_uf = use_freqs_table;
    var a_pp = pos_ptr;
    var a_pf = pos_flags;
    var params = [_]?*anyopaque{ &a_b, &a_rf, &a_sl, &a_nh, &a_hd, &a_ps, &a_th, &a_uf, &a_pp, &a_pf };
    try cuda.launchRaw(func, .{ .grid = .{ .x = n_heads, .y = batch_size * seq_len }, .block = .{ .x = 64 }, .stream = stream }, &params);
}

fn launchSplitQkv(
    func: cuda.Function,
    qkv: DevicePtr,
    q_out: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    seq_len: u32,
    d_model: u32,
    pos_start: u32,
    pos_ptr: DevicePtr,
    use_dev_pos: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const total = seq_len * d_model;
    const grid = (total + 255) / 256;
    var a_qkv = qkv;
    var a_q = q_out;
    var a_k = k_cache;
    var a_v = v_cache;
    var a_sl = seq_len;
    var a_d = d_model;
    var a_ps = pos_start;
    var a_pp = pos_ptr;
    var a_dp = use_dev_pos;
    var params = [_]?*anyopaque{ &a_qkv, &a_q, &a_k, &a_v, &a_sl, &a_d, &a_ps, &a_pp, &a_dp };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

fn launchGqaBatched(
    func: cuda.Function,
    q: DevicePtr,
    k_cache: DevicePtr,
    v_cache: DevicePtr,
    out: DevicePtr,
    batch_size: u32,
    q_len: u32,
    kv_len: u32,
    max_seq: u32,
    q_pos_offset: u32,
    look_ahead: u32,
    window: u32,
    prompt_len: u32,
    prompt_bias: f32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    params_ptr: DevicePtr,
    dev_mode: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    var a_q = q;
    var a_k = k_cache;
    var a_v = v_cache;
    var a_o = out;
    var a_ql = q_len;
    var a_kl = kv_len;
    var a_ms = max_seq;
    var a_qo = q_pos_offset;
    var a_la = look_ahead;
    var a_w = window;
    var a_pl = prompt_len;
    var a_pb = prompt_bias;
    var a_nh = n_heads;
    var a_nkv = n_kv_heads;
    var a_hd = head_dim;
    var a_sc = scale;
    var a_pp = params_ptr;
    var a_dm = dev_mode;
    var params = [_]?*anyopaque{ &a_q, &a_k, &a_v, &a_o, &a_ql, &a_kl, &a_ms, &a_qo, &a_la, &a_w, &a_pl, &a_pb, &a_nh, &a_nkv, &a_hd, &a_sc, &a_pp, &a_dm };
    try cuda.launchRaw(func, .{ .grid = .{ .x = n_heads, .y = batch_size * q_len }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

fn launchMatmulF32(
    func: cuda.Function,
    x: DevicePtr,
    w: DevicePtr,
    bias: DevicePtr,
    y: DevicePtr,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const gx = (n_cols + 3) / 4;
    var a_x = x;
    var a_w = w;
    var a_b = bias;
    var a_y = y;
    var a_m = m_rows;
    var a_n = n_cols;
    var a_k = k_dim;
    var a_hb = has_bias;
    var params = [_]?*anyopaque{ &a_x, &a_w, &a_b, &a_y, &a_m, &a_n, &a_k, &a_hb };
    try cuda.launchRaw(func, .{ .grid = .{ .x = gx, .y = m_rows }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

fn launchMatmulQ80Dp4a(
    func: cuda.Function,
    x: DevicePtr,
    w: DevicePtr,
    bias: DevicePtr,
    y: DevicePtr,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const gx = (n_cols + 3) / 4;
    const gy = (m_rows + 7) / 8;
    var a_x = x;
    var a_w = w;
    var a_b = bias;
    var a_y = y;
    var a_m = m_rows;
    var a_n = n_cols;
    var a_k = k_dim;
    var a_hb = has_bias;
    var params = [_]?*anyopaque{ &a_x, &a_w, &a_b, &a_y, &a_m, &a_n, &a_k, &a_hb };
    try cuda.launchRaw(func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

fn launchTranspose2d(func: cuda.Function, inp: DevicePtr, out: DevicePtr, rows: u32, cols: u32, stream: ?cuda.Stream) cuda.Error!void {
    const total = rows * cols;
    const grid = (total + 255) / 256;
    var a_i = inp;
    var a_o = out;
    var a_r = rows;
    var a_c = cols;
    var params = [_]?*anyopaque{ &a_i, &a_o, &a_r, &a_c };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}
