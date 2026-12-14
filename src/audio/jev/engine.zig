//! Pure-Zig CUDA Driver API engine for `FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny` (`#87`).
//!
//! Single-forward-pass (non-autoregressive) audio decision model (~0.9B):
//! - **0 MiB VRAM at rest**; `~720 MiB` warm VRAM (`language_model.embed_tokens` 508 MiB stays
//!   on disk for zero-VRAM CPU row lookup) with `VramArbiter` residency & idle-TTL eviction.
//! - Runs Whisper 128-mel -> 5L Qwen3 audio encoder -> 4x adaptor -> 24L Qwen3.5-0.8B
//!   (18L Gated DeltaNet + 6L Full GQA) -> `Choice`/`Noul`/`Score` heads in `~5-15 ms` on RTX 3090.

const std = @import("std");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const wav_mod = @import("../wav.zig");
const audio_root = @import("../root.zig");
const gguf_mod = @import("gguf.zig");
const mel_mod = @import("whisper_mel.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

/// Hard default VRAM ceiling (`22 GiB`, `AGENTS.md`).
pub const default_vram_ceiling_bytes: u64 = 22 * 1024 * 1024 * 1024;
/// Maximum sequence length supported by `Qwen-Audio-3.1-Jev-Tiny` (matching `JevProcessor`).
pub const max_seq_len: u32 = 2048;
/// Maximum audio mel frames per window (`60 s` at `100 fps`).
pub const max_mel_frames: u32 = 6000;

/// Built-in 7-class CAMEO emotion labels matching `/home/vsidot/void/audio-jev-bench/bench_mood.py`.
pub const mood_criteria = [_][]const u8{
    "anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise",
};

/// Errors returned by `JevEngine`.
pub const Error = error{
    InvalidAudio,
    InvalidRequest,
    SequenceTooLong,
    VramLimitExceeded,
    OutOfMemory,
} || cuda.Error || gguf_mod.Error || mel_mod.Error || tokenizer.Error;

/// Optional `VramArbiter` residency hook (identical pattern to `Cohere2Stt` / `Voxtream3Tts`).
pub const ResidencyHook = struct {
    ctx: *anyopaque,
    acquireFn: *const fn (ctx: *anyopaque, need_bytes: u64) void,
    releaseFn: *const fn (ctx: *anyopaque, stay_resident: bool) void,
};

/// Jev decision head kind.
pub const TaskKind = enum {
    choice,
    noul,
    score,
};

/// Built-in voice-assistant presets validated on `/home/vsidot/void/audio-jev-bench/`.
pub const Preset = enum {
    mood,
    eou,
    barge_in,
};

/// Full decision request (`Choice`, `Noul`, or `Score`).
pub const DecideRequest = struct {
    /// Mono floating-point PCM in `[-1.0, 1.0]`.
    pcm: []const f32,
    sample_rate: u32 = 16_000,
    task: TaskKind,
    question_id: []const u8 = "q1",
    question: []const u8,
    /// Pre-serialized compact JSON criteria string (e.g. `{"anger":"anger",...}` or `{"true":"...","false":"..."}`).
    criteria_json: []const u8,
    /// Candidate labels for `choice` (2..64) or `score` (2..10); empty for `noul`.
    labels: []const []const u8 = &.{},
};

/// Result of one `JevEngine.decide` forward pass.
pub const DecideResult = struct {
    task: TaskKind,
    /// Highest-probability option index (for `choice`) or `0`/`1` (`noul` >= 0.5).
    top_index: usize = 0,
    /// Probability of `top_index` (`choice`) or `sigmoid(noul_logit)` (`noul`).
    probability: f32 = 0.0,
    /// Raw `noul` logit (`sigmoid(noul_logit) == probability` when `task == .noul`).
    noul_logit: f32 = 0.0,
    /// Expected score `sum(i * p_i)` when `task == .score`.
    score: f32 = 0.0,
    /// Softmax distribution over `labels.len` (owned by caller's `gpa`, empty for `noul`).
    probabilities: []f32 = &.{},
    /// Raw 64 choice logits (first `n` active).
    choice_logits: [64]f32 = @splat(0.0),
    /// End-to-end wall time (`ms`), frontend mel time (`ms`), GPU compute time (`ms`).
    elapsed_ms: f64 = 0.0,
    mel_ms: f64 = 0.0,
    gpu_ms: f64 = 0.0,

    /// Free owned probability slice.
    pub fn deinit(self: *DecideResult, gpa: Allocator) void {
        if (self.probabilities.len > 0) gpa.free(self.probabilities);
        self.* = undefined;
    }
};

/// Maps a 7-class CAMEO emotion label (`mood_criteria[idx]`) to a coarse 4-class voice tag.
pub fn coarseMoodLabel(label: []const u8) []const u8 {
    if (std.mem.eql(u8, label, "anger") or std.mem.eql(u8, label, "disgust")) return "frustrated";
    if (std.mem.eql(u8, label, "fear") or std.mem.eql(u8, label, "sadness")) return "worried_down";
    if (std.mem.eql(u8, label, "joy") or std.mem.eql(u8, label, "surprise")) return "positive";
    return "neutral";
}

const KernelFns = struct {
    module: cuda.Module,
    conv1d_gelu: cuda.Function,
    adaptor_pack: cuda.Function,
    rms_norm: cuda.Function,
    silu_mul: cuda.Function,
    matmul_q8: cuda.Function,
    audio_qk_rope: cuda.Function,
    audio_attn: cuda.Function,
    causal_conv1d_silu: cuda.Function,
    gated_deltanet: cuda.Function,
    full_q_rope: cuda.Function,
    full_k_rope: cuda.Function,
    full_attn: cuda.Function,

    fn load(kernel_image: [:0]const u8) cuda.Error!KernelFns {
        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernel_image, &jit);
        errdefer module.unload() catch |err| std.log.warn("jev module unload failed: {t}", .{err});
        return .{
            .module = module,
            .conv1d_gelu = try module.function("jevConv1dGelu"),
            .adaptor_pack = try module.function("jevAdaptorPack"),
            .rms_norm = try module.function("jevRmsNorm"),
            .silu_mul = try module.function("jevSiluMul"),
            .matmul_q8 = try module.function("jevMatmulQ8"),
            .audio_qk_rope = try module.function("jevAudioQkRope128"),
            .audio_attn = try module.function("jevAudioBlockCausalAttn128"),
            .causal_conv1d_silu = try module.function("jevCausalConv1dSilu"),
            .gated_deltanet = try module.function("jevGatedDeltaNet128"),
            .full_q_rope = try module.function("jevFullQUnpackNormRope256"),
            .full_k_rope = try module.function("jevFullKNormRope256"),
            .full_attn = try module.function("jevFullCausalAttnGqa256"),
        };
    }

    fn unload(self: *KernelFns) void {
        self.module.unload() catch |err| std.log.warn("jev module unload failed: {t}", .{err});
        self.* = undefined;
    }
};

const ScratchLayout = struct {
    // Audio buffers (reused for text backbone after audio adaptor completes!):
    off_mel: u64,
    off_a1: u64,
    off_a2: u64,
    off_a_norm: u64,
    off_a_q: u64,
    off_a_k: u64,
    off_a_v: u64,
    off_a_ao: u64,
    off_a_gate: u64,
    off_a_up: u64,
    off_adapt_in: u64,
    off_adapt_h: u64,
    off_acoustic: u64,
    // Text backbone buffers (aliased cleanly after `off_acoustic`!):
    off_x: u64,
    off_t_norm: u64,
    off_qkv_raw: u64,
    off_qkv: u64,
    off_z: u64,
    off_a: u64,
    off_b: u64,
    off_ao: u64,
    off_gate: u64,
    off_up: u64,
    off_head_out: u64,
    total_bytes: u64,

    fn init(n_frames: u32, n_seq: u32) ScratchLayout {
        const f_u64: u64 = @max(n_frames, 16);
        const t1: u64 = (f_u64 + 1) / 2;
        const t2: u64 = (t1 + 1) / 2;
        const chunks: u64 = (t2 + 3) / 4;
        const s_u64: u64 = @max(n_seq, 16);

        var cur: u64 = 0;
        const off_acoustic = cur;
        cur = alignUp(cur + chunks * 1024 * @sizeOf(f32), 256);
        const branch_base = cur;

        // Branch A: Audio encoder + adaptor scratch
        var ca = branch_base;
        const off_mel = ca;
        ca = alignUp(ca + f_u64 * 128 * @sizeOf(f32), 256);
        const off_a1 = ca;
        ca = alignUp(ca + t1 * 1280 * @sizeOf(f32), 256);
        const off_a2 = ca;
        ca = alignUp(ca + t2 * 1536 * @sizeOf(f32), 256);
        const off_a_norm = ca;
        ca = alignUp(ca + t2 * 1536 * @sizeOf(f32), 256);
        const off_a_q = ca;
        ca = alignUp(ca + t2 * 2048 * @sizeOf(f32), 256);
        const off_a_k = ca;
        ca = alignUp(ca + t2 * 1024 * @sizeOf(f32), 256);
        const off_a_v = ca;
        ca = alignUp(ca + t2 * 1024 * @sizeOf(f32), 256);
        const off_a_ao = ca;
        ca = alignUp(ca + t2 * 2048 * @sizeOf(f32), 256);
        const off_a_gate = ca;
        ca = alignUp(ca + t2 * 4608 * @sizeOf(f32), 256);
        const off_a_up = ca;
        ca = alignUp(ca + t2 * 4608 * @sizeOf(f32), 256);
        const off_adapt_in = ca;
        ca = alignUp(ca + chunks * 6144 * @sizeOf(f32), 256);
        const off_adapt_h = ca;
        ca = alignUp(ca + chunks * 2048 * @sizeOf(f32), 256);

        // Branch B: Text backbone scratch (reuses exact same VRAM region after `off_acoustic`!)
        var cb = branch_base;
        const off_x = cb;
        cb = alignUp(cb + s_u64 * 1024 * @sizeOf(f32), 256);
        const off_t_norm = cb;
        cb = alignUp(cb + s_u64 * 1024 * @sizeOf(f32), 256);
        const off_qkv_raw = cb;
        cb = alignUp(cb + s_u64 * 6144 * @sizeOf(f32), 256);
        const off_qkv = cb;
        cb = alignUp(cb + s_u64 * 6144 * @sizeOf(f32), 256);
        const off_z = cb;
        cb = alignUp(cb + s_u64 * 2048 * @sizeOf(f32), 256);
        const off_a = cb;
        cb = alignUp(cb + s_u64 * 16 * @sizeOf(f32), 256);
        const off_b = cb;
        cb = alignUp(cb + s_u64 * 16 * @sizeOf(f32), 256);
        const off_ao = cb;
        cb = alignUp(cb + s_u64 * 2048 * @sizeOf(f32), 256);
        const off_gate = cb;
        cb = alignUp(cb + s_u64 * 3584 * @sizeOf(f32), 256);
        const off_up = cb;
        cb = alignUp(cb + s_u64 * 3584 * @sizeOf(f32), 256);
        const off_head_out = cb;
        cb = alignUp(cb + 64 * @sizeOf(f32), 256);

        return .{
            .off_mel = off_mel,
            .off_a1 = off_a1,
            .off_a2 = off_a2,
            .off_a_norm = off_a_norm,
            .off_a_q = off_a_q,
            .off_a_k = off_a_k,
            .off_a_v = off_a_v,
            .off_a_ao = off_a_ao,
            .off_a_gate = off_a_gate,
            .off_a_up = off_a_up,
            .off_adapt_in = off_adapt_in,
            .off_adapt_h = off_adapt_h,
            .off_acoustic = off_acoustic,
            .off_x = off_x,
            .off_t_norm = off_t_norm,
            .off_qkv_raw = off_qkv_raw,
            .off_qkv = off_qkv,
            .off_z = off_z,
            .off_a = off_a,
            .off_b = off_b,
            .off_ao = off_ao,
            .off_gate = off_gate,
            .off_up = off_up,
            .off_head_out = off_head_out,
            .total_bytes = @max(ca, cb),
        };
    }
};

/// Native GPU `Qwen-Audio-3.1-Jev-Tiny` audio decision engine (`0 MiB` VRAM at rest).
pub const JevEngine = struct {
    gpa: Allocator,
    io: std.Io,
    gguf: gguf_mod.JevGguf,
    mel: mel_mod.WhisperMel,
    tok: tokenizer.Tokenizer,
    fns: KernelFns,
    cuda_ctx: ?cuda.Context = null,
    /// Total GPU weight bytes (`~687 MiB`, excluding on-disk 508 MiB F16 `embed_tokens`).
    weights_bytes: u64,
    /// Optional lazily populated pinned host mirror for ~40 ms PCIe reload after TTL eviction.
    w_host: ?[]align(4096) u8 = null,
    /// Active GPU weight arena (`null` when cold / evicted -> `0 MiB` VRAM).
    w_dev: ?DevicePtr = null,
    /// Reusable GPU scratch arena (`null` when cold / evicted).
    sc_dev: ?DevicePtr = null,
    sc_cap: u64 = 0,
    keep_warm_in_vram: bool = true,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,
    residency_hook: ?ResidencyHook = null,
    mu: std.Io.Mutex = .init,

    /// Parse GGUF header, load embedded Whisper mel filterbank + 248k tokenizer, load CUBIN (`0 MiB` weight VRAM).
    pub fn open(gpa: Allocator, io: std.Io, gguf_path: []const u8, kernel_image: [:0]const u8) Error!JevEngine {
        const cuda_ctx = cuda.Context.current() catch null;

        var gguf = try gguf_mod.JevGguf.open(gpa, io, gguf_path);
        errdefer gguf.deinit(gpa);

        const npz = try gguf.readEmbeddedAlloc(gpa, io, "mel_filters.npz");
        defer gpa.free(npz);
        const mel = try mel_mod.WhisperMel.fromNpzBytes(gpa, npz);

        const vocab = try gguf.readEmbeddedAlloc(gpa, io, "vocab.json");
        defer gpa.free(vocab);
        const merges = try gguf.readEmbeddedAlloc(gpa, io, "merges.txt");
        defer gpa.free(merges);
        const tcfg = try gguf.readEmbeddedAlloc(gpa, io, "tokenizer_config.json");
        defer gpa.free(tcfg);
        var tok = try tokenizer.Tokenizer.fromHfSlices(gpa, vocab, merges, tcfg);
        errdefer tok.deinit();

        var fns = try KernelFns.load(kernel_image);
        errdefer fns.unload();

        return .{
            .gpa = gpa,
            .io = io,
            .gguf = gguf,
            .mel = mel,
            .tok = tok,
            .fns = fns,
            .cuda_ctx = cuda_ctx,
            .weights_bytes = gguf.layout.total_bytes,
        };
    }

    /// Release all GPU VRAM, pinned host mirror, tokenizer, and GGUF metadata.
    pub fn deinit(self: *JevEngine) void {
        self.freeGpuLocked();
        if (self.w_host) |h| {
            cuda.memory.freeHost(h) catch |err| std.log.warn("jev w_host free failed: {t}", .{err});
        }
        self.fns.unload();
        self.tok.deinit();
        self.gguf.deinit(self.gpa);
        self.* = undefined;
    }

    /// Total VRAM required while resident (`weights + 48 MiB scratch`).
    pub fn requiredVramBytes(self: *const JevEngine) u64 {
        return self.weights_bytes + 48 * 1024 * 1024;
    }

    /// Evict GPU weights & scratch back to `0 MiB` VRAM (safe to call from `VramArbiter`).
    pub fn evict(self: *JevEngine) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| c.setCurrent() catch |err| std.log.warn("jev evict setCurrent failed: {t}", .{err});
        self.freeGpuLocked();
    }

    /// Type-erased eviction callback for `VramArbiter.register`.
    pub fn evictCallback(raw_ctx: *anyopaque) void {
        const self: *JevEngine = @ptrCast(@alignCast(raw_ctx));
        self.evict();
    }

    /// Run a built-in voice preset (`.mood`, `.eou`, or `.barge_in`) on `pcm`.
    pub fn decidePreset(self: *JevEngine, gpa: Allocator, preset: Preset, pcm: []const f32, sample_rate: u32) Error!DecideResult {
        return switch (preset) {
            .mood => self.decide(gpa, .{
                .pcm = pcm,
                .sample_rate = sample_rate,
                .task = .choice,
                .question_id = "emotion",
                .question = "What emotion is primarily expressed by the speaker in audio_0?",
                .criteria_json = "{\"anger\":\"anger\",\"disgust\":\"disgust\",\"fear\":\"fear\",\"joy\":\"joy\",\"neutral\":\"neutral\",\"sadness\":\"sadness\",\"surprise\":\"surprise\"}",
                .labels = &mood_criteria,
            }),
            .eou => self.decide(gpa, .{
                .pcm = pcm,
                .sample_rate = sample_rate,
                .task = .noul,
                .question_id = "eou",
                .question = "Has the speaker in audio_0 finished their turn?",
                .criteria_json = "{\"true\":\"The speaker has finished speaking and expects a response.\",\"false\":\"The speaker paused mid-thought and intends to continue.\"}",
            }),
            .barge_in => self.decide(gpa, .{
                .pcm = pcm,
                .sample_rate = sample_rate,
                .task = .noul,
                .question_id = "backchannel",
                .question = "Is audio_0 only a brief backchannel acknowledgement such as uh-huh, yeah, okay, or mhm?",
                .criteria_json = "{\"true\":\"The proposition in the question is true.\",\"false\":\"The proposition in the question is false.\"}",
            }),
        };
    }

    /// Run one `Qwen-Audio-3.1-Jev-Tiny` forward pass (`Choice`, `Noul`, or `Score`).
    pub fn decide(self: *JevEngine, gpa: Allocator, req: DecideRequest) Error!DecideResult {
        if (req.pcm.len == 0 or req.question.len == 0) return error.InvalidRequest;
        if (req.task == .choice and (req.labels.len < 2 or req.labels.len > 64)) return error.InvalidRequest;
        if (req.task == .score and (req.labels.len < 2 or req.labels.len > 10)) return error.InvalidRequest;

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| try c.setCurrent();

        const t_total0 = std.Io.Timestamp.now(self.io, .awake);

        // 1. Optional resample to 16 kHz + Whisper 128-mel frontend on CPU.
        var resampled: ?wav_mod.MonoAudio = null;
        defer if (resampled) |*r| r.deinit(gpa);
        const pcm16: []const f32 = if (req.sample_rate != 16_000) blk: {
            const r = try wav_mod.resampleLinear(gpa, req.pcm, req.sample_rate, 16_000);
            resampled = r;
            break :blk r.samples;
        } else req.pcm;

        // Clamp to 60s window (keep last 60s for streaming/EOU safety).
        const max_samples: usize = max_mel_frames * mel_mod.hop_length;
        const pcm_win = if (pcm16.len > max_samples) pcm16[pcm16.len - max_samples ..] else pcm16;

        const mel_res = try self.mel.compute(gpa, pcm_win);
        defer gpa.free(mel_res.features);
        const t_mel1 = std.Io.Timestamp.now(self.io, .awake);
        const mel_ms = @as(f64, @floatFromInt(t_total0.durationTo(t_mel1).nanoseconds)) / 1e6;

        // Audio token count: conv1(s=2) -> conv2(s=2) -> adaptor(4x) = ceil(n_frames / 16).
        const n_frames = mel_res.n_frames;
        const t1: u32 = (n_frames + 1) / 2;
        const t2: u32 = (t1 + 1) / 2;
        const n_audio_toks: u32 = (t2 + 3) / 4;

        // 2. Build Jev compact JSON system prompt + user `<|audio_start|>[0*N]<|audio_end|><decide>`.
        var prompt_toks = try self.buildPromptTokens(gpa, req, n_audio_toks);
        defer prompt_toks.deinit(gpa);
        if (prompt_toks.ids.len > max_seq_len) return error.SequenceTooLong;
        const n_seq: u32 = @intCast(prompt_toks.ids.len);

        // 3. Zero-VRAM CPU embedding lookup for the non-audio tokens (~160 KiB).
        const text_embeds = try self.gguf.lookupEmbeddingsCpu(
            gpa,
            self.io,
            prompt_toks.ids,
            prompt_toks.audio_start,
            n_audio_toks,
        );
        defer gpa.free(text_embeds);

        // 4. Acquire VRAM lease & ensure weights + scratch are resident on GPU.
        const sc_layout = ScratchLayout.init(n_frames, n_seq);
        const need_bytes = self.weights_bytes + sc_layout.total_bytes;
        if (self.residency_hook) |hk| hk.acquireFn(hk.ctx, need_bytes);
        defer {
            if (!self.keep_warm_in_vram) self.freeGpuLocked();
            if (self.residency_hook) |hk| hk.releaseFn(hk.ctx, self.keep_warm_in_vram);
        }

        try self.ensureGpuLoadedLocked(sc_layout.total_bytes);
        const w_dev = self.w_dev.?;
        const sc_dev = self.sc_dev.?;

        const t_gpu0 = std.Io.Timestamp.now(self.io, .awake);

        // 5. Run Audio Encoder (5L Qwen3) + Adaptor -> `off_acoustic [n_audio_toks, 1024]`.
        try self.runAudioEncoderLocked(w_dev, sc_dev, sc_layout, mel_res.features, n_frames, t1, t2, n_audio_toks);

        // 6. Upload text embeddings & splice GPU `off_acoustic` at `audio_start`!
        const x_dev = sc_dev + sc_layout.off_x;
        try cuda.memory.copyHtoD(x_dev, std.mem.sliceAsBytes(text_embeds));
        try cuda.memory.copyDtoDAsync(
            x_dev + @as(u64, prompt_toks.audio_start) * 1024 * @sizeOf(f32),
            sc_dev + sc_layout.off_acoustic,
            @as(usize, n_audio_toks) * 1024 * @sizeOf(f32),
            null,
        );

        // 7. Run 24L Qwen3.5-0.8B hybrid backbone (18 DeltaNet + 6 Full GQA) -> final RMSNorm.
        try self.runTextBackboneLocked(w_dev, sc_dev, sc_layout, n_seq);

        // 8. Run Decision Head on the single `<decide>` hidden vector (row `n_seq - 1`).
        const decide_h = sc_dev + sc_layout.off_t_norm + @as(u64, n_seq - 1) * 1024 * @sizeOf(f32);
        const head_out = sc_dev + sc_layout.off_head_out;
        var res: DecideResult = .{ .task = req.task };

        switch (req.task) {
            .choice => {
                try self.launchMatmulQ8(decide_h, w_dev + self.gguf.layout.head_choice_w, w_dev + self.gguf.layout.head_choice_b, 0, head_out, 1, 64, 1024, 1);
                try cuda.Context.synchronize();
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&res.choice_logits), head_out);
                const k = req.labels.len;
                const probs = try gpa.alloc(f32, k);
                softmaxSlice(res.choice_logits[0..k], probs);
                var best_i: usize = 0;
                for (1..k) |i| {
                    if (probs[i] > probs[best_i]) best_i = i;
                }
                res.top_index = best_i;
                res.probability = probs[best_i];
                res.probabilities = probs;
            },
            .noul => {
                try self.launchMatmulQ8(decide_h, w_dev + self.gguf.layout.head_noul_w, w_dev + self.gguf.layout.head_noul_b, 0, head_out, 1, 1, 1024, 1);
                try cuda.Context.synchronize();
                var logit: [1]f32 = undefined;
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&logit), head_out);
                res.noul_logit = logit[0];
                res.probability = sigmoidF32(logit[0]);
                res.top_index = if (res.probability >= 0.5) 1 else 0;
            },
            .score => {
                try self.launchMatmulQ8(decide_h, w_dev + self.gguf.layout.head_score_w, w_dev + self.gguf.layout.head_score_b, 0, head_out, 1, 10, 1024, 1);
                try cuda.Context.synchronize();
                var logits: [10]f32 = undefined;
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&logits), head_out);
                const k = req.labels.len;
                const probs = try gpa.alloc(f32, k);
                softmaxSlice(logits[0..k], probs);
                var expected: f32 = 0.0;
                var best_i: usize = 0;
                for (0..k) |i| {
                    expected += @as(f32, @floatFromInt(i)) * probs[i];
                    if (probs[i] > probs[best_i]) best_i = i;
                }
                res.top_index = best_i;
                res.probability = probs[best_i];
                res.score = expected;
                res.probabilities = probs;
            },
        }

        const t_end = std.Io.Timestamp.now(self.io, .awake);
        res.mel_ms = mel_ms;
        res.gpu_ms = @as(f64, @floatFromInt(t_gpu0.durationTo(t_end).nanoseconds)) / 1e6;
        res.elapsed_ms = @as(f64, @floatFromInt(t_total0.durationTo(t_end).nanoseconds)) / 1e6;
        return res;
    }

    /// Debug/parity helper: run ONLY Whisper mel + 5L audio encoder + adaptor and return `[n_audio_toks, 1024]`.
    pub fn encodeAudioOnly(self: *JevEngine, gpa: Allocator, pcm16: []const f32) Error![]f32 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| try c.setCurrent();

        const mel_res = try self.mel.compute(gpa, pcm16);
        defer gpa.free(mel_res.features);
        const n_frames = mel_res.n_frames;
        const t1: u32 = (n_frames + 1) / 2;
        const t2: u32 = (t1 + 1) / 2;
        const n_audio_toks: u32 = (t2 + 3) / 4;

        const sc_layout = ScratchLayout.init(n_frames, 32);
        try self.ensureGpuLoadedLocked(sc_layout.total_bytes);
        try self.runAudioEncoderLocked(self.w_dev.?, self.sc_dev.?, sc_layout, mel_res.features, n_frames, t1, t2, n_audio_toks);
        try cuda.Context.synchronize();

        const out = try gpa.alloc(f32, @as(usize, n_audio_toks) * 1024);
        errdefer gpa.free(out);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), self.sc_dev.? + sc_layout.off_acoustic);
        return out;
    }

    /// Return a type-erased `audio_root.DecideBackend` handle for `src/serve/audio_http.zig`.
    pub fn asBackend(self: *JevEngine) audio_root.DecideBackend {
        return .{
            .ctx = self,
            .model_name = "qwen-audio-3.1-jev-tiny",
            .decideFn = decideBackendErased,
            .moodFn = moodBackendErased,
        };
    }

    fn decideBackendErased(ctx: *anyopaque, gpa: Allocator, req: audio_root.DecideHttpRequest) audio_root.BackendError!audio_root.DecideHttpResult {
        const self: *JevEngine = @ptrCast(@alignCast(ctx));
        var r: DecideResult = if (req.preset) |p| blk: {
            const pr: Preset = switch (p) {
                .mood => .mood,
                .eou => .eou,
                .barge_in => .barge_in,
            };
            break :blk self.decidePreset(gpa, pr, req.pcm, req.sample_rate) catch return error.BackendFailed;
        } else blk: {
            const tk: TaskKind = switch (req.task) {
                .choice => .choice,
                .noul => .noul,
                .score => .score,
            };
            break :blk self.decide(gpa, .{
                .pcm = req.pcm,
                .sample_rate = req.sample_rate,
                .task = tk,
                .question_id = req.question_id,
                .question = req.question,
                .criteria_json = req.criteria_json,
                .labels = req.labels,
            }) catch return error.BackendFailed;
        };
        defer r.deinit(gpa);

        const labels: []const []const u8 = if (req.preset) |p|
            (if (p == .mood) &mood_criteria else &.{})
        else
            req.labels;

        const choice_str = if (labels.len > 0 and r.top_index < labels.len)
            try gpa.dupe(u8, labels[r.top_index])
        else
            try gpa.dupe(u8, "");
        errdefer gpa.free(choice_str);

        const coarse_str = if (req.preset == .mood and r.top_index < mood_criteria.len)
            try gpa.dupe(u8, coarseMoodLabel(mood_criteria[r.top_index]))
        else
            try gpa.dupe(u8, "");
        errdefer gpa.free(coarse_str);

        const probs_copy: []f32 = if (r.probabilities.len > 0) try gpa.dupe(f32, r.probabilities) else &.{};
        return .{
            .choice = choice_str,
            .coarse = coarse_str,
            .probability = r.probability,
            .noul_logit = r.noul_logit,
            .score = r.score,
            .probabilities = probs_copy,
            .elapsed_ms = r.elapsed_ms,
        };
    }

    fn moodBackendErased(ctx: *anyopaque, gpa: Allocator, pcm: []const f32, sample_rate: u32) audio_root.BackendError!audio_root.MoodResult {
        const self: *JevEngine = @ptrCast(@alignCast(ctx));
        var r = self.decidePreset(gpa, .mood, pcm, sample_rate) catch return error.BackendFailed;
        defer r.deinit(gpa);
        const raw_label = if (r.top_index < mood_criteria.len) mood_criteria[r.top_index] else "neutral";
        const label = try gpa.dupe(u8, raw_label);
        errdefer gpa.free(label);
        const coarse = try gpa.dupe(u8, coarseMoodLabel(raw_label));
        return .{
            .label = label,
            .coarse = coarse,
            .confidence = r.probability,
            .elapsed_ms = r.elapsed_ms,
        };
    }

    // ========================================================================
    // Internal GPU Execution
    // ========================================================================

    fn runAudioEncoderLocked(
        self: *const JevEngine,
        w_dev: DevicePtr,
        sc_dev: DevicePtr,
        sc: ScratchLayout,
        mel_features: []const f32,
        n_frames: u32,
        t1: u32,
        t2: u32,
        n_audio_toks: u32,
    ) Error!void {
        const ly = self.gguf.layout;
        try cuda.memory.copyHtoD(sc_dev + sc.off_mel, std.mem.sliceAsBytes(mel_features));

        // 1. conv1 (128 -> 1280, k=3, s=2, p=1) + GELU, conv2 (1280 -> 1536, k=3, s=2, p=1) + GELU
        try cuda.launch(self.fns.conv1d_gelu, .{
            .grid = .{ .x = (1280 + 7) / 8, .y = t1 },
            .block = .{ .x = 256 },
        }, .{ sc_dev + sc.off_mel, w_dev + ly.conv1_w, w_dev + ly.conv1_b, sc_dev + sc.off_a1, n_frames, @as(u32, 128), @as(u32, 1280) });

        try cuda.launch(self.fns.conv1d_gelu, .{
            .grid = .{ .x = (1536 + 7) / 8, .y = t2 },
            .block = .{ .x = 256 },
        }, .{ sc_dev + sc.off_a1, w_dev + ly.conv2_w, w_dev + ly.conv2_b, sc_dev + sc.off_a2, t1, @as(u32, 1280), @as(u32, 1536) });

        // 2. 5 Qwen3 audio encoder layers (`D=1536, 16Q/8KV × 128, FFN=4608, block_causal_size=4`).
        const x_dev = sc_dev + sc.off_a2;
        const n_dev = sc_dev + sc.off_a_norm;
        const q_dev = sc_dev + sc.off_a_q;
        const k_dev = sc_dev + sc.off_a_k;
        const v_dev = sc_dev + sc.off_a_v;
        const ao_dev = sc_dev + sc.off_a_ao;
        const g_dev = sc_dev + sc.off_a_gate;
        const u_dev = sc_dev + sc.off_a_up;

        for (ly.audio_layers) |al| {
            // Pre-attention RMSNorm (direct w!)
            try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = t2 }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + al.in_norm, n_dev, @as(u32, 1536), @as(u32, 0) });

            try self.launchMatmulQ8(n_dev, w_dev + al.q_proj, 0, 0, q_dev, t2, 2048, 1536, 0);
            try self.launchMatmulQ8(n_dev, w_dev + al.k_proj, 0, 0, k_dev, t2, 1024, 1536, 0);
            try self.launchMatmulQ8(n_dev, w_dev + al.v_proj, 0, 0, v_dev, t2, 1024, 1536, 0);

            try cuda.launch(self.fns.audio_qk_rope, .{ .grid = .{ .x = t2, .y = 16 }, .block = .{ .x = 32 } }, .{ q_dev, w_dev + al.q_norm, @as(u32, 16), @as(f32, 1_000_000.0) });
            try cuda.launch(self.fns.audio_qk_rope, .{ .grid = .{ .x = t2, .y = 8 }, .block = .{ .x = 32 } }, .{ k_dev, w_dev + al.k_norm, @as(u32, 8), @as(f32, 1_000_000.0) });

            try cuda.launch(self.fns.audio_attn, .{ .grid = .{ .x = t2, .y = 16 }, .block = .{ .x = 32 } }, .{ q_dev, k_dev, v_dev, ao_dev, t2, @as(u32, 16), @as(u32, 8), @as(u32, 4) });

            // o_proj + residual (`flags = 2`)
            try self.launchMatmulQ8(ao_dev, w_dev + al.o_proj, 0, x_dev, x_dev, t2, 1536, 2048, 2);

            // Post-attention RMSNorm + SwiGLU MLP + residual
            try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = t2 }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + al.post_norm, n_dev, @as(u32, 1536), @as(u32, 0) });
            try self.launchMatmulQ8(n_dev, w_dev + al.gate_proj, 0, 0, g_dev, t2, 4608, 1536, 0);
            try self.launchMatmulQ8(n_dev, w_dev + al.up_proj, 0, 0, u_dev, t2, 4608, 1536, 0);
            try cuda.launch(self.fns.silu_mul, .{ .grid = .{ .x = (t2 * 4608 + 255) / 256 }, .block = .{ .x = 256 } }, .{ g_dev, u_dev, g_dev, t2 * 4608 });
            try self.launchMatmulQ8(g_dev, w_dev + al.down_proj, 0, x_dev, x_dev, t2, 1536, 4608, 2);
        }

        // 3. Final audio RMSNorm -> 4x frame pack (`6144`) -> linear1+bias+ReLU (`2048`) -> linear2+bias (`1024`)
        try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = t2 }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + ly.audio_norm, n_dev, @as(u32, 1536), @as(u32, 0) });
        try cuda.launch(self.fns.adaptor_pack, .{ .grid = .{ .x = (n_audio_toks * 6144 + 255) / 256 }, .block = .{ .x = 256 } }, .{ n_dev, sc_dev + sc.off_adapt_in, t2, n_audio_toks, @as(u32, 1536) });
        // `flags = 1 | 4 = 5` (bias + ReLU)
        try self.launchMatmulQ8(sc_dev + sc.off_adapt_in, w_dev + ly.adaptor_l1_w, w_dev + ly.adaptor_l1_b, 0, sc_dev + sc.off_adapt_h, n_audio_toks, 2048, 6144, 5);
        // `flags = 1` (bias only) -> `off_acoustic [n_audio_toks, 1024]`
        try self.launchMatmulQ8(sc_dev + sc.off_adapt_h, w_dev + ly.adaptor_l2_w, w_dev + ly.adaptor_l2_b, 0, sc_dev + sc.off_acoustic, n_audio_toks, 1024, 2048, 1);
    }

    fn runTextBackboneLocked(
        self: *const JevEngine,
        w_dev: DevicePtr,
        sc_dev: DevicePtr,
        sc: ScratchLayout,
        n_seq: u32,
    ) Error!void {
        const ly = self.gguf.layout;
        const x_dev = sc_dev + sc.off_x;
        const n_dev = sc_dev + sc.off_t_norm;
        const qkv_raw = sc_dev + sc.off_qkv_raw;
        const qkv = sc_dev + sc.off_qkv;
        const z_dev = sc_dev + sc.off_z;
        const a_dev = sc_dev + sc.off_a;
        const b_dev = sc_dev + sc.off_b;
        const ao_dev = sc_dev + sc.off_ao;
        const g_dev = sc_dev + sc.off_gate;
        const u_dev = sc_dev + sc.off_up;

        for (ly.text_layers) |layer| {
            switch (layer) {
                .delta => |dl| {
                    // Pre-norm (zero-centered 1+w!)
                    try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = n_seq }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + dl.in_norm, n_dev, @as(u32, 1024), @as(u32, 1) });

                    try self.launchMatmulQ8(n_dev, w_dev + dl.in_proj_qkv, 0, 0, qkv_raw, n_seq, 6144, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + dl.in_proj_z, 0, 0, z_dev, n_seq, 2048, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + dl.in_proj_a, 0, 0, a_dev, n_seq, 16, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + dl.in_proj_b, 0, 0, b_dev, n_seq, 16, 1024, 0);

                    try cuda.launch(self.fns.causal_conv1d_silu, .{
                        .grid = .{ .x = (6144 + 255) / 256, .y = n_seq },
                        .block = .{ .x = 256 },
                    }, .{ qkv_raw, w_dev + dl.conv1d_w, qkv, @as(u32, 6144) });

                    try cuda.launch(self.fns.gated_deltanet, .{
                        .grid = .{ .x = 16 },
                        .block = .{ .x = 256 },
                    }, .{ qkv, z_dev, a_dev, b_dev, w_dev + dl.a_log, w_dev + dl.dt_bias, w_dev + dl.norm_w, ao_dev, n_seq });

                    try self.launchMatmulQ8(ao_dev, w_dev + dl.out_proj, 0, x_dev, x_dev, n_seq, 1024, 2048, 2);

                    // Post-norm (zero-centered 1+w) + SwiGLU MLP + residual
                    try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = n_seq }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + dl.post_norm, n_dev, @as(u32, 1024), @as(u32, 1) });
                    try self.launchMatmulQ8(n_dev, w_dev + dl.gate_proj, 0, 0, g_dev, n_seq, 3584, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + dl.up_proj, 0, 0, u_dev, n_seq, 3584, 1024, 0);
                    try cuda.launch(self.fns.silu_mul, .{ .grid = .{ .x = (n_seq * 3584 + 255) / 256 }, .block = .{ .x = 256 } }, .{ g_dev, u_dev, g_dev, n_seq * 3584 });
                    try self.launchMatmulQ8(g_dev, w_dev + dl.down_proj, 0, x_dev, x_dev, n_seq, 1024, 3584, 2);
                },
                .full => |fl| {
                    // Pre-norm (zero-centered 1+w!)
                    try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = n_seq }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + fl.in_norm, n_dev, @as(u32, 1024), @as(u32, 1) });

                    // Reuse `qkv_raw` (6144 wide) for `q_and_gate [4096]`, and `qkv` (6144 wide) for:
                    // `q_out [0..2048]`, `k_out [2048..2560]`, `v_out [2560..3072]` (all non-overlapping!), `gate_out = z_dev [2048]`!
                    const q_out = qkv;
                    const k_out = qkv + @as(u64, n_seq) * 2048 * @sizeOf(f32);
                    const v_out = k_out + @as(u64, n_seq) * 512 * @sizeOf(f32);

                    try self.launchMatmulQ8(n_dev, w_dev + fl.q_proj, 0, 0, qkv_raw, n_seq, 4096, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + fl.k_proj, 0, 0, k_out, n_seq, 512, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + fl.v_proj, 0, 0, v_out, n_seq, 512, 1024, 0);

                    try cuda.launch(self.fns.full_q_rope, .{ .grid = .{ .x = n_seq, .y = 8 }, .block = .{ .x = 128 } }, .{ qkv_raw, w_dev + fl.q_norm, q_out, z_dev, @as(u32, 8), @as(f32, 10_000_000.0) });
                    try cuda.launch(self.fns.full_k_rope, .{ .grid = .{ .x = n_seq, .y = 2 }, .block = .{ .x = 128 } }, .{ k_out, w_dev + fl.k_norm, @as(u32, 2), @as(f32, 10_000_000.0) });

                    try cuda.launch(self.fns.full_attn, .{ .grid = .{ .x = n_seq, .y = 8 }, .block = .{ .x = 32 } }, .{ q_out, k_out, v_out, z_dev, ao_dev, @as(u32, 8), @as(u32, 2) });

                    try self.launchMatmulQ8(ao_dev, w_dev + fl.o_proj, 0, x_dev, x_dev, n_seq, 1024, 2048, 2);

                    // Post-norm (zero-centered 1+w) + SwiGLU MLP + residual
                    try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = n_seq }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + fl.post_norm, n_dev, @as(u32, 1024), @as(u32, 1) });
                    try self.launchMatmulQ8(n_dev, w_dev + fl.gate_proj, 0, 0, g_dev, n_seq, 3584, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + fl.up_proj, 0, 0, u_dev, n_seq, 3584, 1024, 0);
                    try cuda.launch(self.fns.silu_mul, .{ .grid = .{ .x = (n_seq * 3584 + 255) / 256 }, .block = .{ .x = 256 } }, .{ g_dev, u_dev, g_dev, n_seq * 3584 });
                    try self.launchMatmulQ8(g_dev, w_dev + fl.down_proj, 0, x_dev, x_dev, n_seq, 1024, 3584, 2);
                },
            }
        }

        // Final text RMSNorm (zero-centered 1+w!) into `n_dev`.
        try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = n_seq }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + ly.text_norm, n_dev, @as(u32, 1024), @as(u32, 1) });
    }

    fn launchMatmulQ8(
        self: *const JevEngine,
        x: DevicePtr,
        w_q8: DevicePtr,
        b_bf16: DevicePtr,
        residual: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        m_cols: u32,
        k_dim: u32,
        flags: u32,
    ) cuda.Error!void {
        try cuda.launch(self.fns.matmul_q8, .{
            .grid = .{ .x = (m_cols + 63) / 64, .y = (n_rows + 63) / 64 },
            .block = .{ .x = 128 },
        }, .{ x, w_q8, b_bf16, residual, out, n_rows, m_cols, k_dim, flags });
    }

    fn ensureGpuLoadedLocked(self: *JevEngine, need_scratch: u64) Error!void {
        if (self.w_host == null) {
            const host = try cuda.memory.allocHost(self.weights_bytes);
            errdefer cuda.memory.freeHost(host) catch |err| std.log.warn("jev w_host free failed: {t}", .{err});
            const file = std.Io.Dir.cwd().openFile(self.io, self.gguf.path, .{}) catch return error.OpenFailed;
            defer file.close(self.io);
            for (self.gguf.layout.ops) |op| {
                const n = file.readPositionalAll(self.io, host[op.dev_off..][0..op.n_bytes], op.file_off) catch return error.ReadFailed;
                if (n != op.n_bytes) return error.ReadFailed;
            }
            self.w_host = host;
        }

        if (self.w_dev == null) {
            try checkVramCeiling(self.vram_ceiling_bytes, self.weights_bytes + need_scratch);
            const wd = try cuda.memory.alloc(self.weights_bytes);
            errdefer cuda.memory.free(wd) catch |err| std.log.warn("jev w_dev free failed: {t}", .{err});
            try cuda.memory.copyHtoD(wd, self.w_host.?);
            self.w_dev = wd;
        }

        if (self.sc_dev == null or self.sc_cap < need_scratch) {
            if (self.sc_dev) |old| {
                cuda.memory.free(old) catch |err| std.log.warn("jev sc_dev free failed: {t}", .{err});
                self.sc_dev = null;
                self.sc_cap = 0;
            }
            const cap = alignUp(@max(need_scratch, 32 * 1024 * 1024), 4096);
            try checkVramCeiling(self.vram_ceiling_bytes, cap);
            self.sc_dev = try cuda.memory.alloc(cap);
            self.sc_cap = cap;
        }
    }

    fn freeGpuLocked(self: *JevEngine) void {
        if (self.sc_dev) |sd| {
            cuda.memory.free(sd) catch |err| std.log.warn("jev sc_dev free failed: {t}", .{err});
            self.sc_dev = null;
            self.sc_cap = 0;
        }
        if (self.w_dev) |wd| {
            cuda.memory.free(wd) catch |err| std.log.warn("jev w_dev free failed: {t}", .{err});
            self.w_dev = null;
        }
    }

    const PromptTokens = struct {
        ids: []u32,
        audio_start: usize,
        fn deinit(self: *PromptTokens, gpa: Allocator) void {
            gpa.free(self.ids);
            self.* = undefined;
        }
    };

    fn buildPromptTokens(self: *const JevEngine, gpa: Allocator, req: DecideRequest, n_audio_toks: u32) Error!PromptTokens {
        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(gpa);
        try json_buf.appendSlice(gpa, "<|im_start|>system\nYou are an audio decision model. Base each answer on the supplied audio.\n\n{\"state\":{\"audio\":[{\"id\":\"audio_0\",\"role\":\"input\"}]},\"model\":\"qwen-audio-jev\",\"questions\":{");
        try appendJsonEscaped(gpa, &json_buf, req.question_id);
        try json_buf.appendSlice(gpa, ":{\"type\":\"");
        try json_buf.appendSlice(gpa, @tagName(req.task));
        try json_buf.appendSlice(gpa, "\",\"instructions\":");
        try appendJsonEscaped(gpa, &json_buf, req.question);
        try json_buf.appendSlice(gpa, ",\"criteria\":");
        try json_buf.appendSlice(gpa, req.criteria_json);
        try json_buf.appendSlice(gpa, "}}}<|im_end|>\n<|im_start|>user\n<|audio_start|>");

        const pfx_ids = try self.tok.encode(gpa, json_buf.items, true);
        defer gpa.free(pfx_ids);
        const sfx_ids = try self.tok.encode(gpa, "<|audio_end|><decide>", true);
        defer gpa.free(sfx_ids);

        const total = pfx_ids.len + n_audio_toks + sfx_ids.len;
        const ids = try gpa.alloc(u32, total);
        @memcpy(ids[0..pfx_ids.len], pfx_ids);
        @memset(ids[pfx_ids.len .. pfx_ids.len + n_audio_toks], 0);
        @memcpy(ids[pfx_ids.len + n_audio_toks ..], sfx_ids);
        return .{ .ids = ids, .audio_start = pfx_ids.len };
    }
};

fn appendJsonEscaped(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
}

fn sigmoidF32(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const ex = @exp(x);
    return ex / (1.0 + ex);
}

fn softmaxSlice(logits: []const f32, out: []f32) void {
    var m: f32 = -1e30;
    for (logits) |v| {
        if (v > m) m = v;
    }
    var sum: f32 = 0.0;
    for (logits, 0..) |v, i| {
        const e = @exp(v - m);
        out[i] = e;
        sum += e;
    }
    const inv = if (sum > 0.0) 1.0 / sum else 0.0;
    for (out) |*p| p.* *= inv;
}

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) & ~(a - 1);
}

fn checkVramCeiling(ceiling: u64, need_bytes: u64) Error!void {
    const mem = try cuda.memInfo();
    const used = mem.total - mem.free;
    if (used + need_bytes > ceiling) return error.VramLimitExceeded;
}
