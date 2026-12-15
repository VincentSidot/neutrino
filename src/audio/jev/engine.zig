//! Pure-Zig CUDA Driver API engine for `FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny` (`#87`).
//!
//! Single-forward-pass (non-autoregressive) audio decision model (~0.9B):
//! - **0 MiB VRAM at rest**; `~720 MiB` warm VRAM (`language_model.embed_tokens` 508 MiB stays
//!   on disk for zero-VRAM CPU row lookup) with `VramArbiter` residency & idle-TTL eviction.
//! - Runs Whisper 128-mel -> 5L Qwen3 audio encoder -> 4x adaptor -> 24L Qwen3.5-0.8B
//!   (18L Gated DeltaNet + 6L Full GQA) -> `Choice`/`Noul`/`Score` heads in `~5-15 ms` on RTX 3090.

const std = @import("std");
const log = std.log.scoped(.jev);
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const wav_mod = @import("../wav.zig");
const audio_root = @import("../root.zig");
const gguf_mod = @import("gguf.zig");
const mel_mod = @import("whisper_mel.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;

/// Hard default VRAM ceiling (`22 GiB`, `AGENTS.md`).
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;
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

/// Unified host-level VRAM residency callback (`cuda.transfer.ResourceHook`).
pub const ResidencyHook = cuda.transfer.ResourceHook;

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
    whisper_mel_frame: cuda.Function,
    whisper_mel_norm: cuda.Function,
    conv1d_gelu: cuda.Function,
    adaptor_pack: cuda.Function,
    rms_norm: cuda.Function,
    silu_mul: cuda.Function,
    matmul_q8: cuda.Function,
    matmul_q8_small: cuda.Function,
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
        errdefer module.unload() catch |err| log.warn("jev module unload failed: {t}", .{err});
        return .{
            .module = module,
            .whisper_mel_frame = try module.function("jevWhisperMelFrame"),
            .whisper_mel_norm = try module.function("jevWhisperMelNorm"),
            .conv1d_gelu = try module.function("jevConv1dGelu"),
            .adaptor_pack = try module.function("jevAdaptorPack"),
            .rms_norm = try module.function("jevRmsNorm"),
            .silu_mul = try module.function("jevSiluMul"),
            .matmul_q8 = try module.function("jevMatmulQ8"),
            .matmul_q8_small = try module.function("jevMatmulQ8Small"),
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
        self.module.unload() catch |err| log.warn("jev module unload failed: {t}", .{err});
        self.* = undefined;
    }
};

const max_cached_pfx_len: u32 = 256;
const pfx_cache_slots: usize = 4;
const pfx_conv_layer_bytes: u64 = 3 * 6144 * @sizeOf(f32);
const pfx_conv_all_bytes: u64 = 18 * pfx_conv_layer_bytes;
const pfx_gdn_layer_bytes: u64 = 16 * 128 * 128 * @sizeOf(f32);
const pfx_gdn_all_bytes: u64 = 18 * pfx_gdn_layer_bytes;
const pfx_kv_layer_bytes: u64 = @as(u64, max_cached_pfx_len) * 512 * @sizeOf(f32);
const pfx_kv_all_bytes: u64 = 6 * 2 * pfx_kv_layer_bytes;
const pfx_entry_bytes: u64 = pfx_conv_all_bytes + pfx_gdn_all_bytes + pfx_kv_all_bytes; // ~25.3 MiB

const PrefixCacheEntry = struct {
    valid: bool = false,
    hash: u64 = 0,
    pfx_len: u32 = 0,
    last_used: u64 = 0,
    pfx_ids: []u32 = &.{},
    dev: DevicePtr = 0,

    fn convTailPtr(self: *const PrefixCacheEntry, delta_idx: usize) DevicePtr {
        return self.dev + @as(u64, delta_idx) * pfx_conv_layer_bytes;
    }

    fn gdnStatePtr(self: *const PrefixCacheEntry, delta_idx: usize) DevicePtr {
        return self.dev + pfx_conv_all_bytes + @as(u64, delta_idx) * pfx_gdn_layer_bytes;
    }

    fn kPtr(self: *const PrefixCacheEntry, full_idx: usize) DevicePtr {
        return self.dev + pfx_conv_all_bytes + pfx_gdn_all_bytes + @as(u64, full_idx) * (2 * pfx_kv_layer_bytes);
    }

    fn vPtr(self: *const PrefixCacheEntry, full_idx: usize) DevicePtr {
        return self.kPtr(full_idx) + pfx_kv_layer_bytes;
    }
};

const mel_win_off: u64 = 0;
const mel_cos_off: u64 = 400 * @sizeOf(f32);
const mel_fb_off: u64 = 800 * @sizeOf(f32);
const mel_tables_bytes: u64 = (800 + mel_mod.n_mels * mel_mod.n_bins) * @sizeOf(f32);

const ScratchLayout = struct {
    // Audio buffers (reused for text backbone after audio adaptor completes!):
    off_pcm: u64,
    off_fmax: u64,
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

    fn init(n_samples: u32, n_frames: u32, n_seq: u32) ScratchLayout {
        const samp_u64: u64 = @max(n_samples, 320);
        const f_u64: u64 = @max(n_frames, 16);
        const t1: u64 = (f_u64 + 1) / 2;
        const t2: u64 = (t1 + 1) / 2;
        const chunks: u64 = (t2 + 3) / 4;
        const s_u64: u64 = @max(n_seq, 16);

        var cur: u64 = 0;
        const off_acoustic = cur;
        cur = alignUp(cur + chunks * 1024 * @sizeOf(f32), 256);
        const branch_base = cur;

        // Branch A: GPU Mel + Audio encoder + adaptor scratch
        var ca = branch_base;
        const off_pcm = ca;
        ca = alignUp(ca + samp_u64 * @sizeOf(f32), 256);
        const off_fmax = ca;
        ca = alignUp(ca + f_u64 * @sizeOf(f32), 256);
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
            .off_pcm = off_pcm,
            .off_fmax = off_fmax,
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
    /// GPU Whisper mel tables (`window[400] + cos_tab[400] + mel_fb[128*201]`, `106 KiB`).
    mel_tables_dev: ?DevicePtr = null,
    /// 4-slot LRU system-prefix state cache (`~25.3 MiB/slot`, freed on `evict()`).
    pfx_cache: [pfx_cache_slots]PrefixCacheEntry = @splat(.{}),
    pfx_lru_clock: u64 = 0,
    keep_warm_in_vram: bool = true,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,
    residency_hook: ?ResidencyHook = null,
    /// Reusable per-call scratch arena reset via `.reset(.retain_capacity)` under `mu` (`#77`).
    call_arena: std.heap.ArenaAllocator,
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
            .call_arena = std.heap.ArenaAllocator.init(gpa),
        };
    }

    /// Release all GPU VRAM, pinned host mirror, tokenizer, and GGUF metadata.
    pub fn deinit(self: *JevEngine) void {
        self.freeGpuLocked();
        if (self.w_host) |h| {
            cuda.memory.freeHost(h) catch |err| log.warn("jev w_host free failed: {t}", .{err});
        }
        self.fns.unload();
        self.tok.deinit();
        self.gguf.deinit(self.gpa);
        self.call_arena.deinit();
        self.* = undefined;
    }

    /// Total VRAM required while resident (`weights + 48 MiB scratch + prefix cache headroom`).
    pub fn requiredVramBytes(self: *const JevEngine) u64 {
        return self.weights_bytes + 128 * 1024 * 1024;
    }

    /// Evict GPU weights & scratch back to `0 MiB` VRAM (safe to call from `VramArbiter`).
    pub fn evict(self: *JevEngine) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| c.setCurrent() catch |err| log.warn("jev evict setCurrent failed: {t}", .{err});
        self.freeGpuLocked();
    }

    /// Type-erased eviction callback for `VramArbiter.register`.
    /// Uses `tryLock()` so `VramArbiter` never AB-BA deadlocks with a foreground `decide()`
    /// thread that already holds `self.mu` and is waiting on `VramArbiter`.
    pub fn evictCallback(raw_ctx: *anyopaque) void {
        const self: *JevEngine = @ptrCast(@alignCast(raw_ctx));
        if (!self.mu.tryLock()) return;
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| c.setCurrent() catch |err| log.warn("jev evict setCurrent failed: {t}", .{err});
        self.freeGpuLocked();
    }

    /// Non-reentrant async preload callback for `VramArbiter` `DmaWorker.copy_stream` (`#88` Lot 3.4).
    /// Uses `tryLock()` so speculative background DMA bails immediately if a foreground
    /// request already owns `self.mu` (prevents `engine.mu <-> in_flight_preload` AB-BA deadlock).
    pub fn preloadCallback(raw_ctx: *anyopaque, copy_stream: ?cuda.Stream) bool {
        const self: *JevEngine = @ptrCast(@alignCast(raw_ctx));
        if (!self.mu.tryLock()) return false;
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| c.setCurrent() catch return false;
        self.ensureGpuLoadedOnStreamLocked(32 * 1024 * 1024, copy_stream) catch return false;
        return true;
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

        // 1. Optional resample to 16 kHz and pad tiny inputs to >= 320 samples (matching WhisperFrontend).
        _ = self.call_arena.reset(.retain_capacity);
        const ca = self.call_arena.allocator();

        const pcm16: []const f32 = if (req.sample_rate != 16_000) blk: {
            const r = try wav_mod.resampleLinear(ca, req.pcm, req.sample_rate, 16_000);
            break :blk r.samples;
        } else req.pcm;

        // Clamp to 60s window (keep last 60s for streaming/EOU safety).
        const max_samples: usize = max_mel_frames * mel_mod.hop_length;
        const pcm_raw = if (pcm16.len > max_samples) pcm16[pcm16.len - max_samples ..] else pcm16;
        var pad_buf: [320]f32 = @splat(0.0);
        const pcm_win: []const f32 = if (pcm_raw.len < 320) blk: {
            @memcpy(pad_buf[0..pcm_raw.len], pcm_raw);
            break :blk &pad_buf;
        } else pcm_raw;

        const n_samples: u32 = @intCast(pcm_win.len);
        const n_frames: u32 = n_samples / @as(u32, mel_mod.hop_length);
        if (n_frames == 0) return error.InvalidAudio;
        const t1: u32 = (n_frames + 1) / 2;
        const t2: u32 = (t1 + 1) / 2;
        const n_audio_toks: u32 = (t2 + 3) / 4;

        // 2. Tokenize system prefix `<|im_start|>system ... <|audio_start|>` & suffix `<|audio_end|><decide>`.
        const split = try self.buildPromptSplit(ca, req);
        const pfx_len: u32 = @intCast(split.pfx_ids.len);
        const sfx_len: u32 = @intCast(split.sfx_ids.len);
        const n_tail: u32 = n_audio_toks + sfx_len;
        const total_seq: u32 = pfx_len + n_tail;
        if (total_seq > max_seq_len) return error.SequenceTooLong;

        const use_pfx_cache: bool = (pfx_len >= 3 and pfx_len <= max_cached_pfx_len);
        const pfx_hash: u64 = if (use_pfx_cache) hashTokenIds(split.pfx_ids) else 0;
        const cached_slot_idx: ?usize = if (use_pfx_cache) self.findPrefixCacheLocked(pfx_hash, split.pfx_ids) else null;

        // 3. Acquire VRAM lease & ensure weights, mel tables, and scratch are resident on GPU.
        const sc_n_seq: u32 = if (!use_pfx_cache)
            total_seq
        else if (cached_slot_idx != null)
            n_tail
        else
            @max(pfx_len, n_tail);
        const sc_layout = ScratchLayout.init(n_samples, n_frames, sc_n_seq);
        const extra_pfx: u64 = if (use_pfx_cache and cached_slot_idx == null) pfx_entry_bytes else 0;
        const need_bytes = self.weights_bytes + sc_layout.total_bytes + extra_pfx;
        if (self.residency_hook) |hk| _ = hk.acquire(need_bytes);
        defer {
            if (!self.keep_warm_in_vram) self.freeGpuLocked();
            if (self.residency_hook) |hk| hk.release(self.keep_warm_in_vram);
        }

        try self.ensureGpuLoadedLocked(sc_layout.total_bytes);
        const w_dev = self.w_dev.?;
        const sc_dev = self.sc_dev.?;

        const t_gpu0 = std.Io.Timestamp.now(self.io, .awake);

        // 4. GPU Whisper 128-mel + 5L Qwen3 Audio Encoder + Adaptor -> `off_acoustic [n_audio_toks, 1024]`.
        try self.runGpuMelLocked(sc_dev, sc_layout, pcm_win, n_frames);
        const t_mel1 = std.Io.Timestamp.now(self.io, .awake);
        const mel_ms = @as(f64, @floatFromInt(t_gpu0.durationTo(t_mel1).nanoseconds)) / 1e6;

        try self.runAudioEncoderLocked(w_dev, sc_dev, sc_layout, n_frames, t1, t2, n_audio_toks);

        // 5. Run 24L Qwen3.5-0.8B hybrid backbone (prefix-cached when `3 <= pfx_len <= 256`).
        const x_dev = sc_dev + sc_layout.off_x;
        var out_rows: u32 = total_seq;
        if (use_pfx_cache) {
            const slot = if (cached_slot_idx) |idx| blk: {
                self.pfx_lru_clock += 1;
                self.pfx_cache[idx].last_used = self.pfx_lru_clock;
                break :blk &self.pfx_cache[idx];
            } else blk: {
                // Populate prefix cache entry on miss (`pfx_ids` only -> saves conv tails, GDN states, Full KV).
                const s = try self.allocPrefixSlotLocked(split.pfx_ids, pfx_hash);
                const pfx_embeds = try self.gguf.lookupEmbeddingsCpu(ca, self.io, split.pfx_ids, 0, 0);
                try cuda.memory.copyHtoD(x_dev, std.mem.sliceAsBytes(pfx_embeds));
                try self.runTextBackboneLocked(w_dev, sc_dev, sc_layout, pfx_len, 0, null, s);
                s.valid = true;
                break :blk s;
            };

            // Fast suffix path: copy GPU `off_acoustic` + tiny 2-token CPU `sfx_ids` embedding (~4 KiB!).
            const sfx_embeds = try self.gguf.lookupEmbeddingsCpu(ca, self.io, split.sfx_ids, 0, 0);
            try cuda.memory.copyDtoDAsync(
                x_dev,
                sc_dev + sc_layout.off_acoustic,
                @as(usize, n_audio_toks) * 1024 * @sizeOf(f32),
                null,
            );
            try cuda.memory.copyHtoD(
                x_dev + @as(u64, n_audio_toks) * 1024 * @sizeOf(f32),
                std.mem.sliceAsBytes(sfx_embeds),
            );
            try self.runTextBackboneLocked(w_dev, sc_dev, sc_layout, n_tail, pfx_len, slot, null);
            out_rows = n_tail;
        } else {
            const full_ids = try ca.alloc(u32, total_seq);
            @memcpy(full_ids[0..pfx_len], split.pfx_ids);
            @memset(full_ids[pfx_len .. pfx_len + n_audio_toks], 0);
            @memcpy(full_ids[pfx_len + n_audio_toks ..], split.sfx_ids);

            const text_embeds = try self.gguf.lookupEmbeddingsCpu(ca, self.io, full_ids, pfx_len, n_audio_toks);
            try cuda.memory.copyHtoD(x_dev, std.mem.sliceAsBytes(text_embeds));
            try cuda.memory.copyDtoDAsync(
                x_dev + @as(u64, pfx_len) * 1024 * @sizeOf(f32),
                sc_dev + sc_layout.off_acoustic,
                @as(usize, n_audio_toks) * 1024 * @sizeOf(f32),
                null,
            );
            try self.runTextBackboneLocked(w_dev, sc_dev, sc_layout, total_seq, 0, null, null);
        }

        // 6. Run Decision Head on the single `<decide>` hidden vector (row `out_rows - 1`).
        const decide_h = sc_dev + sc_layout.off_t_norm + @as(u64, out_rows - 1) * 1024 * @sizeOf(f32);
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

    /// Debug/parity helper: run ONLY GPU Whisper mel + 5L audio encoder + adaptor and return `[n_audio_toks, 1024]`.
    pub fn encodeAudioOnly(self: *JevEngine, gpa: Allocator, pcm16: []const f32) Error![]f32 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| try c.setCurrent();

        var pad_buf: [320]f32 = @splat(0.0);
        const pcm_win: []const f32 = if (pcm16.len < 320) blk: {
            @memcpy(pad_buf[0..pcm16.len], pcm16);
            break :blk &pad_buf;
        } else pcm16;
        const n_samples: u32 = @intCast(pcm_win.len);
        const n_frames: u32 = n_samples / @as(u32, mel_mod.hop_length);
        const t1: u32 = (n_frames + 1) / 2;
        const t2: u32 = (t1 + 1) / 2;
        const n_audio_toks: u32 = (t2 + 3) / 4;

        const sc_layout = ScratchLayout.init(n_samples, n_frames, 32);
        try self.ensureGpuLoadedLocked(sc_layout.total_bytes);
        try self.runGpuMelLocked(self.sc_dev.?, sc_layout, pcm_win, n_frames);
        try self.runAudioEncoderLocked(self.w_dev.?, self.sc_dev.?, sc_layout, n_frames, t1, t2, n_audio_toks);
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

    fn runGpuMelLocked(
        self: *const JevEngine,
        sc_dev: DevicePtr,
        sc: ScratchLayout,
        pcm_win: []const f32,
        n_frames: u32,
    ) Error!void {
        const mt = self.mel_tables_dev.?;
        const pcm_dev = sc_dev + sc.off_pcm;
        const fmax_dev = sc_dev + sc.off_fmax;
        const mel_dev = sc_dev + sc.off_mel;
        try cuda.memory.copyHtoD(pcm_dev, std.mem.sliceAsBytes(pcm_win));
        try cuda.launch(self.fns.whisper_mel_frame, .{
            .grid = .{ .x = n_frames },
            .block = .{ .x = 256 },
        }, .{
            pcm_dev,
            @as(u32, @intCast(pcm_win.len)),
            mt + mel_win_off,
            mt + mel_cos_off,
            mt + mel_fb_off,
            mel_dev,
            fmax_dev,
        });
        try cuda.launch(self.fns.whisper_mel_norm, .{
            .grid = .{ .x = (n_frames * 128 + 255) / 256 },
            .block = .{ .x = 256 },
        }, .{ mel_dev, fmax_dev, n_frames });
    }

    fn runAudioEncoderLocked(
        self: *const JevEngine,
        w_dev: DevicePtr,
        sc_dev: DevicePtr,
        sc: ScratchLayout,
        n_frames: u32,
        t1: u32,
        t2: u32,
        n_audio_toks: u32,
    ) Error!void {
        const ly = self.gguf.layout;

        // 1. conv1 (128 -> 1280, k=3, s=2, p=1) + GELU, conv2 (1280 -> 1536, k=3, s=2, p=1) + GELU (HMMA.16816 64x64)
        try cuda.launch(self.fns.conv1d_gelu, .{
            .grid = .{ .x = (1280 + 63) / 64, .y = (t1 + 63) / 64 },
            .block = .{ .x = 128 },
        }, .{ sc_dev + sc.off_mel, w_dev + ly.conv1_w, w_dev + ly.conv1_b, sc_dev + sc.off_a1, n_frames, @as(u32, 128), @as(u32, 1280) });

        try cuda.launch(self.fns.conv1d_gelu, .{
            .grid = .{ .x = (1536 + 63) / 64, .y = (t2 + 63) / 64 },
            .block = .{ .x = 128 },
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
        pos_offset: u32,
        read_cache: ?*const PrefixCacheEntry,
        write_cache: ?*const PrefixCacheEntry,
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

        var delta_idx: usize = 0;
        var full_idx: usize = 0;
        for (ly.text_layers) |layer| {
            switch (layer) {
                .delta => |dl| {
                    defer delta_idx += 1;
                    // Pre-norm (zero-centered 1+w!)
                    try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = n_seq }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + dl.in_norm, n_dev, @as(u32, 1024), @as(u32, 1) });

                    try self.launchMatmulQ8(n_dev, w_dev + dl.in_proj_qkv, 0, 0, qkv_raw, n_seq, 6144, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + dl.in_proj_z, 0, 0, z_dev, n_seq, 2048, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + dl.in_proj_a, 0, 0, a_dev, n_seq, 16, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + dl.in_proj_b, 0, 0, b_dev, n_seq, 16, 1024, 0);

                    if (write_cache) |wc| {
                        // Save last 3 rows of `qkv_raw` for subsequent causal `Conv1d(k=4)` calls.
                        const tail_src = qkv_raw + @as(u64, n_seq - 3) * 6144 * @sizeOf(f32);
                        try cuda.memory.copyDtoDAsync(wc.convTailPtr(delta_idx), tail_src, pfx_conv_layer_bytes, null);
                    }

                    const prev_tail_ptr: DevicePtr = if (read_cache) |rc| rc.convTailPtr(delta_idx) else 0;
                    const has_prev: u32 = if (read_cache != null) 1 else 0;
                    try cuda.launch(self.fns.causal_conv1d_silu, .{
                        .grid = .{ .x = (6144 + 255) / 256, .y = n_seq },
                        .block = .{ .x = 256 },
                    }, .{ qkv_raw, w_dev + dl.conv1d_w, prev_tail_ptr, qkv, @as(u32, 6144), has_prev });

                    const state_io: DevicePtr = if (read_cache) |rc|
                        rc.gdnStatePtr(delta_idx)
                    else if (write_cache) |wc|
                        wc.gdnStatePtr(delta_idx)
                    else
                        0;
                    const state_flags: u32 = (if (read_cache != null) @as(u32, 1) else 0) |
                        (if (write_cache != null) @as(u32, 2) else 0);
                    try cuda.launch(self.fns.gated_deltanet, .{
                        .grid = .{ .x = 16 },
                        .block = .{ .x = 256 },
                    }, .{ qkv, z_dev, a_dev, b_dev, w_dev + dl.a_log, w_dev + dl.dt_bias, w_dev + dl.norm_w, state_io, ao_dev, n_seq, state_flags });

                    try self.launchMatmulQ8(ao_dev, w_dev + dl.out_proj, 0, x_dev, x_dev, n_seq, 1024, 2048, 2);

                    // Post-norm (zero-centered 1+w) + SwiGLU MLP + residual
                    try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = n_seq }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + dl.post_norm, n_dev, @as(u32, 1024), @as(u32, 1) });
                    try self.launchMatmulQ8(n_dev, w_dev + dl.gate_proj, 0, 0, g_dev, n_seq, 3584, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + dl.up_proj, 0, 0, u_dev, n_seq, 3584, 1024, 0);
                    try cuda.launch(self.fns.silu_mul, .{ .grid = .{ .x = (n_seq * 3584 + 255) / 256 }, .block = .{ .x = 256 } }, .{ g_dev, u_dev, g_dev, n_seq * 3584 });
                    try self.launchMatmulQ8(g_dev, w_dev + dl.down_proj, 0, x_dev, x_dev, n_seq, 1024, 3584, 2);
                },
                .full => |fl| {
                    defer full_idx += 1;
                    // Pre-norm (zero-centered 1+w!)
                    try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = n_seq }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + fl.in_norm, n_dev, @as(u32, 1024), @as(u32, 1) });

                    const q_out = qkv;
                    const k_out = qkv + @as(u64, n_seq) * 2048 * @sizeOf(f32);
                    const v_out = k_out + @as(u64, n_seq) * 512 * @sizeOf(f32);

                    try self.launchMatmulQ8(n_dev, w_dev + fl.q_proj, 0, 0, qkv_raw, n_seq, 4096, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + fl.k_proj, 0, 0, k_out, n_seq, 512, 1024, 0);
                    try self.launchMatmulQ8(n_dev, w_dev + fl.v_proj, 0, 0, v_out, n_seq, 512, 1024, 0);

                    try cuda.launch(self.fns.full_q_rope, .{ .grid = .{ .x = n_seq, .y = 8 }, .block = .{ .x = 128 } }, .{ qkv_raw, w_dev + fl.q_norm, q_out, z_dev, @as(u32, 8), pos_offset, @as(f32, 10_000_000.0) });
                    try cuda.launch(self.fns.full_k_rope, .{ .grid = .{ .x = n_seq, .y = 2 }, .block = .{ .x = 128 } }, .{ k_out, w_dev + fl.k_norm, @as(u32, 2), pos_offset, @as(f32, 10_000_000.0) });

                    if (write_cache) |wc| {
                        const kv_bytes: usize = @as(usize, n_seq) * 512 * @sizeOf(f32);
                        try cuda.memory.copyDtoDAsync(wc.kPtr(full_idx), k_out, kv_bytes, null);
                        try cuda.memory.copyDtoDAsync(wc.vPtr(full_idx), v_out, kv_bytes, null);
                    }

                    const k_pfx: DevicePtr = if (read_cache) |rc| rc.kPtr(full_idx) else 0;
                    const v_pfx: DevicePtr = if (read_cache) |rc| rc.vPtr(full_idx) else 0;
                    const pfx_len: u32 = if (read_cache) |rc| rc.pfx_len else 0;
                    try cuda.launch(self.fns.full_attn, .{ .grid = .{ .x = n_seq, .y = 8 }, .block = .{ .x = 32 } }, .{ q_out, k_out, v_out, k_pfx, v_pfx, z_dev, ao_dev, @as(u32, 8), @as(u32, 2), pfx_len });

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

        // Final text RMSNorm (zero-centered 1+w!) into `n_dev` (skip when populating prefix cache only).
        if (write_cache == null) {
            try cuda.launch(self.fns.rms_norm, .{ .grid = .{ .x = n_seq }, .block = .{ .x = 256 } }, .{ x_dev, w_dev + ly.text_norm, n_dev, @as(u32, 1024), @as(u32, 1) });
        }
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
        if (n_rows <= 32) {
            try cuda.launch(self.fns.matmul_q8_small, .{
                .grid = .{ .x = (m_cols + 15) / 16, .y = (n_rows + 15) / 16 },
                .block = .{ .x = 64 },
            }, .{ x, w_q8, b_bf16, residual, out, n_rows, m_cols, k_dim, flags });
        } else {
            try cuda.launch(self.fns.matmul_q8, .{
                .grid = .{ .x = (m_cols + 63) / 64, .y = (n_rows + 31) / 32 },
                .block = .{ .x = 128 },
            }, .{ x, w_q8, b_bf16, residual, out, n_rows, m_cols, k_dim, flags });
        }
    }

    fn ensureGpuLoadedLocked(self: *JevEngine, need_scratch: u64) Error!void {
        return self.ensureGpuLoadedOnStreamLocked(need_scratch, null);
    }

    fn ensureGpuLoadedOnStreamLocked(self: *JevEngine, need_scratch: u64, copy_stream: ?cuda.Stream) Error!void {
        if (self.w_host == null) {
            const host = try cuda.memory.allocHost(self.weights_bytes);
            errdefer cuda.memory.freeHost(host) catch |err| log.warn("jev w_host free failed: {t}", .{err});
            const file = std.Io.Dir.cwd().openFile(self.io, self.gguf.path, .{}) catch return error.OpenFailed;
            defer file.close(self.io);
            for (self.gguf.layout.ops) |op| {
                const n = file.readPositionalAll(self.io, host[op.dev_off..][0..op.n_bytes], op.file_off) catch return error.ReadFailed;
                if (n != op.n_bytes) return error.ReadFailed;
            }
            self.w_host = host;
        }

        if (self.w_dev == null) {
            try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, self.weights_bytes + need_scratch + mel_tables_bytes);
            const wd = try cuda.memory.alloc(self.weights_bytes);
            errdefer cuda.memory.free(wd) catch |err| log.warn("jev w_dev free failed: {t}", .{err});
            if (copy_stream) |s| {
                try cuda.memory.copyHtoDAsync(wd, self.w_host.?, s);
            } else {
                try cuda.memory.copyHtoD(wd, self.w_host.?);
            }
            self.w_dev = wd;
        }

        if (self.mel_tables_dev == null) {
            const mt = try cuda.memory.alloc(mel_tables_bytes);
            errdefer cuda.memory.free(mt) catch |err| log.warn("jev mel_tables free failed: {t}", .{err});
            var cos_tab: [400]f32 = undefined;
            for (0..400) |m| {
                cos_tab[m] = @floatCast(@cos(2.0 * std.math.pi * @as(f64, @floatFromInt(m)) / 400.0));
            }
            try cuda.memory.copyHtoD(mt + mel_win_off, std.mem.sliceAsBytes(&self.mel.window));
            try cuda.memory.copyHtoD(mt + mel_cos_off, std.mem.sliceAsBytes(&cos_tab));
            try cuda.memory.copyHtoD(mt + mel_fb_off, std.mem.sliceAsBytes(&self.mel.mel_fb));
            self.mel_tables_dev = mt;
        }

        if (self.sc_dev == null or self.sc_cap < need_scratch) {
            if (self.sc_dev) |old| {
                cuda.memory.free(old) catch |err| log.warn("jev sc_dev free failed: {t}", .{err});
                self.sc_dev = null;
                self.sc_cap = 0;
            }
            const cap = alignUp(@max(need_scratch, 32 * 1024 * 1024), 4096);
            try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, cap);
            self.sc_dev = try cuda.memory.alloc(cap);
            self.sc_cap = cap;
        }
        if (copy_stream) |s| try s.synchronize();
    }

    fn findPrefixCacheLocked(self: *const JevEngine, hash: u64, pfx_ids: []const u32) ?usize {
        for (self.pfx_cache, 0..) |e, i| {
            if (e.valid and e.hash == hash and e.pfx_ids.len == pfx_ids.len and std.mem.eql(u32, e.pfx_ids, pfx_ids)) {
                return i;
            }
        }
        return null;
    }

    fn allocPrefixSlotLocked(self: *JevEngine, pfx_ids: []const u32, hash: u64) Error!*PrefixCacheEntry {
        var victim: usize = 0;
        var oldest: u64 = std.math.maxInt(u64);
        for (self.pfx_cache, 0..) |e, i| {
            if (!e.valid) {
                victim = i;
                break;
            }
            if (e.last_used < oldest) {
                oldest = e.last_used;
                victim = i;
            }
        }
        const slot = &self.pfx_cache[victim];
        if (slot.dev == 0) {
            try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, pfx_entry_bytes);
            slot.dev = try cuda.memory.alloc(pfx_entry_bytes);
        }
        if (slot.pfx_ids.len > 0) self.gpa.free(slot.pfx_ids);
        slot.pfx_ids = try self.gpa.dupe(u32, pfx_ids);
        self.pfx_lru_clock += 1;
        slot.valid = false;
        slot.hash = hash;
        slot.pfx_len = @intCast(pfx_ids.len);
        slot.last_used = self.pfx_lru_clock;
        return slot;
    }

    fn freeGpuLocked(self: *JevEngine) void {
        for (&self.pfx_cache) |*e| {
            if (e.dev != 0) {
                cuda.memory.free(e.dev) catch |err| log.warn("jev pfx_cache free failed: {t}", .{err});
                e.dev = 0;
            }
            if (e.pfx_ids.len > 0) {
                self.gpa.free(e.pfx_ids);
                e.pfx_ids = &.{};
            }
            e.valid = false;
            e.pfx_len = 0;
            e.hash = 0;
            e.last_used = 0;
        }
        if (self.mel_tables_dev) |mt| {
            cuda.memory.free(mt) catch |err| log.warn("jev mel_tables free failed: {t}", .{err});
            self.mel_tables_dev = null;
        }
        if (self.sc_dev) |sd| {
            cuda.memory.free(sd) catch |err| log.warn("jev sc_dev free failed: {t}", .{err});
            self.sc_dev = null;
            self.sc_cap = 0;
        }
        if (self.w_dev) |wd| {
            cuda.memory.free(wd) catch |err| log.warn("jev w_dev free failed: {t}", .{err});
            self.w_dev = null;
        }
    }

    const PromptSplit = struct {
        pfx_ids: []u32,
        sfx_ids: []u32,
        fn deinit(self: *PromptSplit, gpa: Allocator) void {
            gpa.free(self.pfx_ids);
            gpa.free(self.sfx_ids);
            self.* = undefined;
        }
    };

    fn buildPromptSplit(self: *const JevEngine, gpa: Allocator, req: DecideRequest) Error!PromptSplit {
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
        errdefer gpa.free(pfx_ids);
        const sfx_ids = try self.tok.encode(gpa, "<|audio_end|><decide>", true);
        return .{ .pfx_ids = pfx_ids, .sfx_ids = sfx_ids };
    }
};

fn hashTokenIds(ids: []const u32) u64 {
    return std.hash.Wyhash.hash(0x9e3779b97f4a7c15, std.mem.sliceAsBytes(ids));
}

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

test "coarseMoodLabel maps fine FR/EN prosody labels to 4 coarse classes" {
    try std.testing.expectEqualStrings("neutral", coarseMoodLabel("neutral"));
    try std.testing.expectEqualStrings("positive", coarseMoodLabel("joy"));
    try std.testing.expectEqualStrings("positive", coarseMoodLabel("surprise"));
    try std.testing.expectEqualStrings("frustrated", coarseMoodLabel("anger"));
    try std.testing.expectEqualStrings("frustrated", coarseMoodLabel("disgust"));
    try std.testing.expectEqualStrings("worried_down", coarseMoodLabel("sadness"));
    try std.testing.expectEqualStrings("worried_down", coarseMoodLabel("fear"));
    try std.testing.expectEqualStrings("neutral", coarseMoodLabel("unknown"));
}

test "ScratchLayout aligns all audio and text backbone buffers to 256 bytes without overlapping acoustic output" {
    const s_short = ScratchLayout.init(1600, 10, 64);
    const s_long = ScratchLayout.init(48_000, 300, 256);

    for ([_]ScratchLayout{ s_short, s_long }) |sc| {
        try std.testing.expectEqual(@as(u64, 0), sc.off_acoustic);
        try std.testing.expectEqual(@as(u64, 0), sc.off_pcm % 256);
        try std.testing.expectEqual(@as(u64, 0), sc.off_mel % 256);
        try std.testing.expectEqual(@as(u64, 0), sc.off_x % 256);
        try std.testing.expectEqual(@as(u64, 0), sc.off_head_out % 256);
        try std.testing.expectEqual(@as(u64, 0), sc.total_bytes % 256);
        // Text backbone aliases with audio scratch strictly AFTER acoustic output.
        try std.testing.expectEqual(sc.off_pcm, sc.off_x);
        try std.testing.expect(sc.off_x > sc.off_acoustic);
        try std.testing.expect(sc.total_bytes > sc.off_head_out);
    }
    try std.testing.expect(s_long.total_bytes > s_short.total_bytes);
}

test "appendJsonEscaped, hashTokenIds, sigmoidF32, softmaxSlice, and DecideResult.deinit are leak-free and accurate" {
    const gpa = std.testing.allocator;

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try appendJsonEscaped(gpa, &buf, "say \"hi\"\n\\path\t\r");
    try std.testing.expectEqualStrings("\"say \\\"hi\\\"\\n\\\\path\\t\\r\"", buf.items);

    const a = [_]u32{ 1, 2, 3, 4 };
    const b = [_]u32{ 1, 2, 3, 5 };
    try std.testing.expectEqual(hashTokenIds(&a), hashTokenIds(&a));
    try std.testing.expect(hashTokenIds(&a) != hashTokenIds(&b));

    try std.testing.expectApproxEqAbs(@as(f32, 0.5), sigmoidF32(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sigmoidF32(20.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), sigmoidF32(-20.0), 1e-6);

    const logits = [_]f32{ 1000.0, 1002.0, 999.0 };
    var probs: [3]f32 = undefined;
    softmaxSlice(&logits, &probs);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), probs[0] + probs[1] + probs[2], 1e-5);
    try std.testing.expect(probs[1] > probs[0] and probs[0] > probs[2]);

    var res: DecideResult = .{
        .task = .choice,
        .top_index = 1,
        .probability = probs[1],
        .probabilities = try gpa.dupe(f32, &probs),
    };
    res.deinit(gpa);
}
