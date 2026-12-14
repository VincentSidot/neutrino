//! Pure-Zig CUDA Driver API streaming runner for **VoXtream3 + Mimi** (`#74`).
//!
//! Residency lifecycle (mirrors `Cohere2Stt` and integrates with `VramArbiter`):
//! - `open()` validates the VoXtream3 GGUF stacks (`temp_former`, `dep_former`,
//!   `mog_head`), `model_cpu.safetensors`, `phoneme_vocab.json`, `config.json`,
//!   and Kyutai Mimi (`tokenizer-e351c8d8-checkpoint125.safetensors`), opens
//!   `libespeak-ng.so.1` via `dlopen`, and loads `kernels_tts.cubin`
//!   (**0 MiB weight VRAM at rest**).
//! - On first `synthesize()`, weights are lazily staged into page-locked host
//!   RAM (`pinned_host`, ~775 MiB total) and DMA'd onto GPU (~30 ms PCIe 4.0).
//! - `evictFromGpu()` releases 100% of GPU weight, KV-cache, and scratch VRAM
//!   (`0.00 MiB` VRAM delta at rest).
//! - Streams `1920` float32 PCM samples (`80 ms` @ `24 kHz`) per frame into
//!   `audio.PcmSink` and checks `cancel_flag` before every frame for `< 5 ms`
//!   barge-in cancellation.

const std = @import("std");
const cuda = @import("cuda");
const audio = @import("../root.zig");
const phonemizer = @import("phonemizer.zig");
const safetensors = @import("safetensors.zig");
const gguf_mod = @import("voxtream3_gguf.zig");
const mimi_mod = @import("mimi.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = safetensors.SafetensorsFile;

/// Hard card-wide VRAM ceiling (22 GiB) matching `AGENTS.md` machine safety.
pub const default_vram_ceiling_bytes: u64 = 22 * 1024 * 1024 * 1024;
/// VoXtream3 / Mimi native output sample rate (24 kHz).
pub const output_sample_rate: u32 = 24000;
/// Hidden dimension across `phone_former`, `temp_former`, `dep_former`, and `mog_head`.
pub const d_model: u32 = 1024;
/// Intermediate FFN dimension across all VoXtream3 stacks.
pub const ffn_dim: u32 = 4096;
/// Audio vocabulary size per embedded codebook (`2048` Mimi + `UNK(2048)` + `PAD(2049)`).
pub const audio_vocab_size: u32 = 2050;
/// Active Mimi RVQ codebook vocabulary size (`2048`).
pub const mimi_vocab_size: u32 = 2048;
/// Special token ID representing masked/unconditional CFG audio frames.
pub const audio_unk_token: u16 = 2048;
/// Special token ID representing delayed padding audio frames.
pub const audio_pad_token: u16 = 2049;
/// Semantic head output dimension (`6` phone shift states × `2050` tokens).
pub const sem_head_rows: u32 = 12300;
/// Number of phoneme pointer shift states predicted jointly with `c0`.
pub const num_phone_states: u32 = 6;
/// Number of AR acoustic codebooks predicted by `dep_former` before the MoG head.
pub const mog_ar_levels: u32 = 3;
/// Number of embedded codebooks (`1` semantic + `3` AR acoustic; remaining `28` via MoG latent).
pub const num_embedded_codebooks: u32 = 4;
/// Total codebooks in Mimi prompts.
pub const num_codebooks: u32 = 32;
/// MoG continuous latent dimension (`256`).
pub const mog_latent_dim: u32 = 256;
/// Number of isotropic Gaussian components in the VoXtream3 MoG head (`1024`).
pub const mog_num_components: u32 = 1024;
/// Low-rank basis rank of each MoG component (`64`).
pub const mog_low_rank: u32 = 64;
/// Maximum phoneme sequence length supported by GPU scratch buffers.
pub const max_phone_seq: u32 = 512;
/// Maximum audio frame sequence length supported by `temp_former` KV cache.
pub const max_audio_seq: u32 = 768;
/// Sliding attention window for `temp_former` (frames).
pub const audio_window_size: u32 = 625;
/// Sliding attention window for `phone_former` (phoneme rows).
pub const phone_window_size: u32 = 625;
/// Maximum look-ahead window for `phone_former` (`5` rows per layer).
pub const phone_look_ahead: u32 = 5;
/// Delay between semantic token `c0` and acoustic codebooks (`1` frame = 80 ms).
pub const audio_delay_frames: u32 = 1;

const phone_attr_offsets = [6]u32{ 0, 4, 6, 11, 13, 31 };

/// Phoneme pointer state map (`state -> {shift, num_tokens}`) matching `generator.json`.
const ShiftRule = struct { shift: u32, count: u32 };
const phoneme_index_map = [6]ShiftRule{
    .{ .shift = 0, .count = 1 },
    .{ .shift = 0, .count = 2 },
    .{ .shift = 1, .count = 1 },
    .{ .shift = 1, .count = 2 },
    .{ .shift = 2, .count = 1 },
    .{ .shift = 2, .count = 2 },
};

/// Optional host-level VRAM residency callback (wired to `VramArbiter` by `neutrino-serve`).
pub const ResidencyHook = struct {
    ctx: *anyopaque,
    /// Called before allocating `need_bytes` on GPU so the arbiter can shrink elastic MoE slabs.
    acquireFn: *const fn (ctx: *anyopaque, need_bytes: u64) bool,
    /// Called after GPU execution finishes (`keep_resident = true` when warm TTL is active).
    releaseFn: *const fn (ctx: *anyopaque, keep_resident: bool) void,
};

/// Startup paths for `Voxtream3Tts.open`.
pub const OpenConfig = struct {
    /// Directory containing VoXtream3 GGUFs (`*-q8_0.gguf`), `model_cpu.safetensors`,
    /// `phoneme_vocab.json`, and `config.json`.
    model_dir: []const u8,
    /// Path to Kyutai Mimi weights (`tokenizer-e351c8d8-checkpoint125.safetensors`).
    mimi_path: []const u8,
    /// Optional directory containing precomputed `<voice>.vxp` speaker prompt files.
    voices_dir: ?[]const u8 = null,
    /// Default voice name used when request asks for `"default"` or an unknown name.
    default_voice: []const u8 = "amy",
};

/// Per-frame trace record captured when `SynthesizeOptions.trace` is non-null.
pub const StepTrace = struct {
    step: u32,
    pred_shift: u32,
    c0: u32,
    ar: [3]u32,
    temp_h: [2 * d_model]f32,
    c0_logits: [2 * sem_head_rows]f32,
    latent_input: [d_model]f32,
    acoustic_latent: [mog_latent_dim]f32,
    has_mimi: bool = false,
    mimi_emb: [mimi_mod.embed_dim]f32 = undefined,
    mimi_up: [mimi_mod.embed_dim * 2]f32 = undefined,
    mimi_tr: [mimi_mod.embed_dim * 2]f32 = undefined,
    mimi_pcm: [mimi_mod.frame_samples]f32 = undefined,
};

/// Optional parity trace sink populated during `synthesizeWithOptions`.
pub const ParityTrace = struct {
    phone_emb: ?[]f32 = null,
    steps: []StepTrace = &.{},
    steps_written: usize = 0,
};

/// Fine-grained synthesis controls (sampling vs deterministic greedy parity).
pub const SynthesizeOptions = struct {
    /// Use deterministic greedy argmax (for exact numerical parity against reference dumps).
    greedy: bool = false,
    /// Optional explicit cap on autoregressive frame steps (`0` = default max 3750 = 5 min).
    max_steps: u32 = 0,
    /// Tuned acoustic sampling defaults (`0.7 / 0.82` reduces mid-utterance timbre
    /// glitches vs raw `0.9 / 0.9` while keeping natural expressivity).
    temperature: f32 = 0.7,
    top_p: f32 = 0.82,
    top_k: u32 = 50,
    cfg_gamma: f32 = 2.0,
    cfg_ac_gamma: f32 = 2.0,
    mog_cfg_gamma: f32 = 2.0,
    /// PRNG seed for reproducible stochastic sampling.
    seed: u64 = 42,
    /// Silent opening frames tolerated before abandoning a draw and redrawing (`0` disables retry).
    start_retry_frames: u32 = 0,
    /// Total draws attempted when opening on silence before keeping the last draw.
    start_retry_attempts: u32 = 1,
    /// Leading silent frames preserved immediately ahead of speech onset (`generator.json`: `1`).
    start_lead_in_frames: u32 = 1,
    /// Optional VoXtream3 speaking-rate guidance (`2.0..6.0`, where `4.0` = 1.0x natural pace).
    /// `null` leaves duration unguided (natural voice tempo).
    speaking_rate: ?f32 = null,
    /// Optional pre-encoded phoneme rows `[2][L][7]` (cond + uncond, including prompt+EOS) for exact parity tests.
    override_phone_tokens: ?[]const i32 = null,
    override_phone_len: u32 = 0,
    /// Optional parity trace capture sink.
    trace: ?*ParityTrace = null,
};

/// Errors returned while opening or running `Voxtream3Tts`.
pub const Error = error{
    OutOfMemory,
    VramLimitExceeded,
    MissingVoicePrompt,
    InvalidConfig,
    SequenceTooLong,
    Aborted,
} || cuda.Error || gguf_mod.Error || safetensors.Error || mimi_mod.Error || phonemizer.Error;

const LlamaLayerRef = struct {
    attn_norm: u64,
    attn_q: u64,
    attn_k: u64,
    attn_v: u64,
    attn_o: u64,
    ffn_norm: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_down: u64,
};

const MogLayerRef = struct {
    ffn_norm: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_down: u64,
    post_ffw_norm: u64,
};

const CpuHostRefs = struct {
    phone_emb: u64,
    phone_attr_emb: u64,
    lang_emb: u64,
    audio_emb: u64,
    mog_codebooks: u64,
    mog_input_special: u64,
    total_bytes: u64,
};

const CpuWeightsRef = struct {
    phone_layers: [6]LlamaLayerRef,
    phone_norm: u64,
    spk_emb_proj: u64,
    mog_ar_head: u64,
    mog_input_proj_w: u64,
    mog_input_proj_b: u64,
    mog_prefix_proj: u64,
    mog_temp_proj: u64,
    mog_step_emb: u64,
    mog_proj_logits: u64,
    mog_proj_mu_res: u64,
    mog_proj_log_std: u64,
    mog_proj_mus_q8: u64,
    mog_proj_mus_scale: u64,
    mog_low_mat_q8: u64,
    mog_low_mat_scale: u64,
    total_bytes: u64,
};

/// Whether to pack `temp_former` 12L linear weights into `Q4_0` on the fly
/// (keeping `sem_head`, `dep_former`, and `mog_head` strictly in `Q8_0`).
/// Measured `Q4_0` on `temp_former` dropped `cos(temp_h)` to `0.9898` (< `0.995`),
/// while `Q8_0 + dp4a` keeps `0.9999` — so `false` is the default.
pub const temp_former_q4_0: bool = false;

const TempRefs = struct {
    layers: [12]LlamaLayerRef,
    output_norm: u64,
    rope_freqs: u64,
    sem_head: u64,
    total_bytes: u64,
};

const DepRefs = struct {
    layers: [2]LlamaLayerRef,
    output_norm: u64,
    rope_freqs: u64,
    total_bytes: u64,
};

const MogRefs = struct {
    layers: [3]MogLayerRef,
    output_norm: u64,
    total_bytes: u64,
};

const WorkLayout = struct {
    // PhoneFormer buffers (`2 * max_phone_seq * d_model`)
    phone_x: DevicePtr,
    phone_norm: DevicePtr,
    phone_q: DevicePtr,
    phone_k: DevicePtr,
    phone_v: DevicePtr,
    phone_attn: DevicePtr,
    phone_gate: DevicePtr,
    phone_up: DevicePtr,
    // TempFormer buffers (`2 * max_audio_seq * d_model` prefill & decode)
    temp_x: DevicePtr,
    temp_norm: DevicePtr,
    temp_q: DevicePtr,
    temp_k_tmp: DevicePtr,
    temp_v_tmp: DevicePtr,
    temp_attn: DevicePtr,
    temp_gate: DevicePtr,
    temp_up: DevicePtr,
    temp_k_cache: DevicePtr, // 12L * 2 * max_audio_seq * 256
    temp_v_cache: DevicePtr, // 12L * 2 * max_audio_seq * 256
    sem_logits: DevicePtr, // 2 * 12300
    // DepFormer + MoG buffers (tiny: max 2 batch × 2 seq)
    dep_x: DevicePtr, // 2 * 2 * 1024
    dep_norm: DevicePtr, // 2 * 2 * 1024
    dep_q: DevicePtr, // 2 * 2 * 1024
    dep_k_tmp: DevicePtr, // 2 * 2 * 256
    dep_v_tmp: DevicePtr, // 2 * 2 * 256
    dep_attn: DevicePtr, // 2 * 2 * 1024
    dep_gate: DevicePtr, // 2 * 2 * 4096
    dep_up: DevicePtr, // 2 * 2 * 4096
    dep_k_cache: DevicePtr, // 2L * 2 * 8 * 256
    dep_v_cache: DevicePtr, // 2L * 2 * 8 * 256
    ar_logits: DevicePtr, // 2 * 2050
    // MoG head scratch
    mog_x: DevicePtr, // 2 * 1024
    mog_norm: DevicePtr, // 2 * 1024
    mog_gate: DevicePtr, // 2 * 4096
    mog_up: DevicePtr, // 2 * 4096
    mog_down: DevicePtr, // 2 * 1024
    mog_tmp: DevicePtr, // 2 * 1024
    mog_h_cfg: DevicePtr, // 1024
    mog_logits: DevicePtr, // 1024
    mog_mu_res: DevicePtr, // 256
    mog_log_std: DevicePtr, // 1
    mog_mus: DevicePtr, // 64
    mog_mean: DevicePtr, // 256
    mog_lat_in: DevicePtr, // 256
    mog_lat_out: DevicePtr, // 1024
    spk_in: DevicePtr, // 192
    spk_out: DevicePtr, // 1024
    temp_step_params: DevicePtr, // [4] u32: { kv_pos, prompt_len, bitCast(prompt_bias), 0 }
    total_bytes: u64,

    fn next(cur: *u64, base: DevicePtr, elems: u64) DevicePtr {
        const off = align256(cur.*);
        cur.* = off + elems * @sizeOf(f32);
        return base + off;
    }

    fn init(base: DevicePtr) WorkLayout {
        var cur: u64 = 0;
        var w: WorkLayout = undefined;
        // Overlay `phone_*` and `temp_*` transient activation buffers (never active concurrently!).
        const p_rows: u64 = 2 * @as(u64, max_phone_seq);
        const scratch_start = cur;
        w.phone_x = next(&cur, base, p_rows * d_model);
        w.phone_norm = next(&cur, base, p_rows * d_model);
        w.phone_q = next(&cur, base, p_rows * d_model);
        w.phone_k = next(&cur, base, p_rows * 256);
        w.phone_v = next(&cur, base, p_rows * 256);
        w.phone_attn = next(&cur, base, p_rows * d_model);
        w.phone_gate = next(&cur, base, p_rows * ffn_dim);
        w.phone_up = next(&cur, base, p_rows * ffn_dim);
        const after_phone = cur;

        var t_cur = scratch_start;
        const t_prefill_rows: u64 = 2 * 512; // max prompt length ~512 frames (~40 s)
        w.temp_x = next(&t_cur, base, t_prefill_rows * d_model);
        w.temp_norm = next(&t_cur, base, t_prefill_rows * d_model);
        w.temp_q = next(&t_cur, base, t_prefill_rows * d_model);
        w.temp_k_tmp = next(&t_cur, base, t_prefill_rows * 256);
        w.temp_v_tmp = next(&t_cur, base, t_prefill_rows * 256);
        w.temp_attn = next(&t_cur, base, t_prefill_rows * d_model);
        w.temp_gate = next(&t_cur, base, t_prefill_rows * ffn_dim);
        w.temp_up = next(&t_cur, base, t_prefill_rows * ffn_dim);
        cur = @max(after_phone, t_cur);

        const kv_elems: u64 = 12 * 2 * @as(u64, max_audio_seq) * 256;
        w.temp_k_cache = next(&cur, base, kv_elems);
        w.temp_v_cache = next(&cur, base, kv_elems);
        w.sem_logits = next(&cur, base, 2 * sem_head_rows);

        w.dep_x = next(&cur, base, 4 * d_model);
        w.dep_norm = next(&cur, base, 4 * d_model);
        w.dep_q = next(&cur, base, 4 * d_model);
        w.dep_k_tmp = next(&cur, base, 4 * 256);
        w.dep_v_tmp = next(&cur, base, 4 * 256);
        w.dep_attn = next(&cur, base, 4 * d_model);
        w.dep_gate = next(&cur, base, 4 * ffn_dim);
        w.dep_up = next(&cur, base, 4 * ffn_dim);
        w.dep_k_cache = next(&cur, base, 2 * 2 * 8 * 256);
        w.dep_v_cache = next(&cur, base, 2 * 2 * 8 * 256);
        w.ar_logits = next(&cur, base, 2 * audio_vocab_size);

        w.mog_x = next(&cur, base, 2 * d_model);
        w.mog_norm = next(&cur, base, 2 * d_model);
        w.mog_gate = next(&cur, base, 2 * ffn_dim);
        w.mog_up = next(&cur, base, 2 * ffn_dim);
        w.mog_down = next(&cur, base, 2 * d_model);
        w.mog_tmp = next(&cur, base, 2 * d_model);
        w.mog_h_cfg = next(&cur, base, d_model);
        w.mog_logits = next(&cur, base, mog_num_components);
        w.mog_mu_res = next(&cur, base, mog_latent_dim);
        w.mog_log_std = next(&cur, base, 4);
        w.mog_mus = next(&cur, base, mog_low_rank);
        w.mog_mean = next(&cur, base, mog_latent_dim);
        w.mog_lat_in = next(&cur, base, mog_latent_dim);
        w.mog_lat_out = next(&cur, base, d_model);
        w.spk_in = next(&cur, base, 192);
        w.spk_out = next(&cur, base, d_model);
        w.temp_step_params = next(&cur, base, 4);
        w.total_bytes = align256(cur);
        return w;
    }
};

/// Compiled pure-Zig NVPTX **VoXtream3 + Mimi** streaming TTS engine.
pub const Voxtream3Tts = struct {
    gpa: Allocator,
    io: std.Io,
    manifest: gguf_mod.Voxtream3Manifest,
    cpu_sf: SafetensorsFile,
    cpu_host_refs: CpuHostRefs,
    cpu_refs: CpuWeightsRef,
    temp_refs: TempRefs,
    dep_refs: DepRefs,
    mog_refs: MogRefs,
    mimi: mimi_mod.MimiDecoder,
    mimi_latent_scale: f32,
    espeak: ?phonemizer.EspeakPhonemizer,

    voices_dir: ?[]u8,
    default_voice: []u8,
    voices: std.StringHashMapUnmanaged(phonemizer.VoicePrompt) = .empty,

    module: cuda.Module,
    mimi_fns: mimi_mod.KernelFns,
    fn_rms_norm: cuda.Function,
    fn_copy_to_kv: cuda.Function,
    fn_matmul_q80_dp4a: cuda.Function,
    fn_matmul_q40_dp4a: cuda.Function,
    fn_matmul_bf16: cuda.Function,
    fn_matmul_split_q8: cuda.Function,
    fn_gated_act: cuda.Function,

    mu: std.Io.Mutex = .init,
    next_seed: std.atomic.Value(u64) = .init(42),
    cuda_ctx: ?cuda.Context = null,
    stream: ?cuda.Stream = null,
    vram_ceiling_bytes: u64 = default_vram_ceiling_bytes,
    keep_warm_in_vram: bool = true,
    residency_hook: ?ResidencyHook = null,

    // Lazily staged host-only lookup tables (`47.6 MiB`, never uploaded to GPU)
    // and page-locked GPU weight mirrors.
    host_cpu_tables: ?[]u8 = null,
    pinned_cpu: ?cuda.memory.HostBuffer = null,
    pinned_temp: ?cuda.memory.HostBuffer = null,
    pinned_dep: ?cuda.memory.HostBuffer = null,
    pinned_mog: ?cuda.memory.HostBuffer = null,

    // GPU resident buffers (`null` when evicted).
    gpu_cpu: ?DevicePtr = null,
    gpu_temp: ?DevicePtr = null,
    gpu_dep: ?DevicePtr = null,
    gpu_mog: ?DevicePtr = null,
    gpu_work: ?DevicePtr = null,

    // Cached executable CUDA Graphs for per-frame streaming (`null` when evicted).
    use_cuda_graphs: bool = true,
    graph_temp_decode: ?cuda.GraphExec = null,
    graph_dep: [mog_ar_levels]?cuda.GraphExec = @splat(null),
    graph_mog_mlp: ?cuda.GraphExec = null,
    graph_mog_proj: ?cuda.GraphExec = null,

    // Exact `(voice, lang)` prompt prefix cache (receptive field of 6L look_ahead=5 is 30 rows,
    // so positions `0..prompt_len - 31` are 100% text-independent and bit-exact).
    cached_prompt_voice_ptr: usize = 0,
    cached_prompt_lang_id: u32 = std.math.maxInt(u32),
    cached_prompt_len: u32 = 0,
    cached_prefix_len: u32 = 0,
    cached_prompt_audio_host: ?[]f32 = null, // [2 * prompt_len * d_model] (audio-only part)
    cached_spk_proj_host: [2 * d_model]f32 = @splat(0.0),
    gpu_prefix_k: ?DevicePtr = null,
    gpu_prefix_v: ?DevicePtr = null,
    gpu_phone_prefix_k: ?DevicePtr = null,
    gpu_phone_prefix_v: ?DevicePtr = null,

    /// Opens VoXtream3 + Mimi checkpoints and loads `kernel_image` (**0 MiB weight VRAM**).
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        cfg: OpenConfig,
        kernel_image: [:0]const u8,
    ) Error!Voxtream3Tts {
        var manifest = try gguf_mod.loadDir(gpa, io, cfg.model_dir);
        errdefer manifest.deinit(gpa);

        const cpu_path = try gpa.print("{s}/model_cpu.safetensors", .{cfg.model_dir});
        defer gpa.free(cpu_path);
        var cpu_sf = try SafetensorsFile.open(gpa, io, cpu_path);
        errdefer cpu_sf.deinit();

        const cpu_host_refs = try resolveCpuHostRefs(&cpu_sf);
        const cpu_refs = try resolveCpuRefs(&cpu_sf);
        const temp_refs = try resolveTempRefs(&manifest.temp_former);
        const dep_refs = try resolveDepRefs(&manifest.dep_former);
        const mog_refs = try resolveMogRefs(&manifest.mog_head);

        var mimi = try mimi_mod.MimiDecoder.open(gpa, io, cfg.mimi_path);
        errdefer mimi.deinit();

        // Compute exact `mimi_latent_scale = ||rvq_rest.layer0|| / ||mog_codebooks[0]||`.
        const mog_cb_norm = try computeMogCodebook0Norm(gpa, io, &cpu_sf);
        const mimi_latent_scale: f32 = @floatCast(mimi.rvq_rest_layer0_norm / mog_cb_norm);

        const espeak = phonemizer.EspeakPhonemizer.open(io) catch null;
        errdefer if (espeak) |*e| {
            var tmp = e.*;
            tmp.deinit();
        };

        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernel_image, &jit);
        errdefer module.unload() catch |err| std.log.warn("voxtream3 module unload failed on errdefer: {t}", .{err});

        const mimi_fns: mimi_mod.KernelFns = .{
            .prep_conv_in = try module.function("ttsPrepConvIn"),
            .causal_conv1d_fp16 = try module.function("ttsCausalConv1dFp16"),
            .streaming_convtr = try module.function("ttsStreamingConvTranspose1d"),
            .streaming_convtr_fp16 = try module.function("ttsStreamingConvTranspose1dFp16"),
            .elu = try module.function("ttsElu"),
            .gelu_erf = try module.function("ttsGeluErf"),
            .add_scale = try module.function("ttsAddScale"),
            .layer_norm = try module.function("ttsLayerNorm"),
            .rope_interleaved = try module.function("ttsRopeInterleaved"),
            .split_qkv = try module.function("ttsSplitQkv"),
            .gqa_batched = try module.function("ttsGqaBatched"),
            .matmul_f32 = try module.function("ttsMatmulF32"),
            .matmul_q80_dp4a = try module.function("ttsMatmulQ80Dp4a"),
            .transpose_2d = try module.function("ttsTranspose2d"),
        };

        const voices_dir_dup = if (cfg.voices_dir) |d| try gpa.dupe(u8, d) else null;
        errdefer if (voices_dir_dup) |d| gpa.free(d);
        const def_voice_dup = try gpa.dupe(u8, cfg.default_voice);
        errdefer gpa.free(def_voice_dup);

        // Dedicated high-priority non-blocking CUDA stream (`#79`) so real-time
        // VoXtream3 + Mimi frames preempt background Qwen4 work on sm_86.
        const tts_stream: ?cuda.Stream = cuda.Stream.createHighPriority(.{ .non_blocking = true }) catch null;
        mimi.stream = tts_stream;

        return .{
            .gpa = gpa,
            .io = io,
            .manifest = manifest,
            .cpu_sf = cpu_sf,
            .cpu_host_refs = cpu_host_refs,
            .cpu_refs = cpu_refs,
            .temp_refs = temp_refs,
            .dep_refs = dep_refs,
            .mog_refs = mog_refs,
            .mimi = mimi,
            .mimi_latent_scale = mimi_latent_scale,
            .espeak = espeak,
            .voices_dir = voices_dir_dup,
            .default_voice = def_voice_dup,
            .cuda_ctx = cuda.Context.current() catch null,
            .stream = tts_stream,
            .module = module,
            .mimi_fns = mimi_fns,
            .fn_rms_norm = try module.function("ttsRmsNorm"),
            .fn_copy_to_kv = try module.function("ttsCopyToKv"),
            .fn_matmul_q80_dp4a = try module.function("ttsMatmulQ80Dp4a"),
            .fn_matmul_q40_dp4a = try module.function("ttsMatmulQ40Dp4a"),
            .fn_matmul_bf16 = try module.function("ttsMatmulBf16"),
            .fn_matmul_split_q8 = try module.function("ttsMatmulSplitQ8"),
            .fn_gated_act = try module.function("ttsGatedAct"),
        };
    }

    /// Releases all GPU buffers, pinned mirrors, loaded voices, and CUDA module.
    pub fn deinit(self: *Voxtream3Tts) void {
        self.evictFromGpu();
        if (self.host_cpu_tables) |buf| self.gpa.free(buf);
        if (self.pinned_cpu) |h| cuda.memory.freeHost(h) catch |err| std.log.warn("voxtream3 freeHost cpu failed: {t}", .{err});
        if (self.pinned_temp) |h| cuda.memory.freeHost(h) catch |err| std.log.warn("voxtream3 freeHost temp failed: {t}", .{err});
        if (self.pinned_dep) |h| cuda.memory.freeHost(h) catch |err| std.log.warn("voxtream3 freeHost dep failed: {t}", .{err});
        if (self.pinned_mog) |h| cuda.memory.freeHost(h) catch |err| std.log.warn("voxtream3 freeHost mog failed: {t}", .{err});
        self.mimi.deinit();
        if (self.espeak) |*e| e.deinit();
        var vit = self.voices.iterator();
        while (vit.next()) |entry| {
            self.gpa.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.gpa);
        }
        self.voices.deinit(self.gpa);
        if (self.voices_dir) |d| self.gpa.free(d);
        self.gpa.free(self.default_voice);
        self.module.unload() catch |err| std.log.warn("voxtream3 module unload failed: {t}", .{err});
        if (self.stream) |s| s.destroy() catch |err| std.log.warn("voxtream3 stream destroy failed: {t}", .{err});
        self.cpu_sf.deinit();
        self.manifest.deinit(self.gpa);
        self.* = undefined;
    }

    /// Registers a `.vxp` speaker prompt file under `voice_name` (e.g. `"amy"`).
    pub fn registerVoiceFile(self: *Voxtream3Tts, voice_name: []const u8, vxp_path: []const u8) Error!void {
        var prompt = try phonemizer.VoicePrompt.loadFile(self.gpa, self.io, vxp_path);
        errdefer prompt.deinit(self.gpa);
        const gop = try self.voices.getOrPut(self.gpa, voice_name);
        if (gop.found_existing) {
            gop.value_ptr.deinit(self.gpa);
            gop.value_ptr.* = prompt;
        } else {
            gop.key_ptr.* = try self.gpa.dupe(u8, voice_name);
            gop.value_ptr.* = prompt;
        }
    }

    /// Total GPU VRAM required when VoXtream3 + Mimi are resident.
    pub fn requiredVramBytes(self: *const Voxtream3Tts) u64 {
        return self.cpu_refs.total_bytes +
            self.temp_refs.total_bytes +
            self.dep_refs.total_bytes +
            self.mog_refs.total_bytes +
            WorkLayout.init(0).total_bytes +
            self.mimi.requiredVramBytes();
    }

    /// Returns whether weights are currently resident on GPU.
    pub fn isOnGpu(self: *const Voxtream3Tts) bool {
        return self.gpu_temp != null and self.gpu_work != null;
    }

    /// Releases 100% of GPU weight, cached CUDA Graphs, KV-cache, and scratch VRAM (`0 MiB` at rest).
    pub fn evictFromGpu(self: *Voxtream3Tts) void {
        if (self.cuda_ctx) |c| c.setCurrent() catch |err| std.log.warn("voxtream3 setCurrent on evict failed: {t}", .{err});
        if (self.stream) |s| s.synchronize() catch |err| std.log.warn("voxtream3 stream sync on evict failed: {t}", .{err});
        inline for (.{ &self.graph_temp_decode, &self.graph_mog_mlp, &self.graph_mog_proj }) |gslot| {
            if (gslot.*) |exec| {
                exec.destroy() catch |err| std.log.warn("voxtream3 destroy graph_exec failed: {t}", .{err});
                gslot.* = null;
            }
        }
        for (&self.graph_dep) |*gslot| {
            if (gslot.*) |exec| {
                exec.destroy() catch |err| std.log.warn("voxtream3 destroy dep graph_exec failed: {t}", .{err});
                gslot.* = null;
            }
        }
        self.mimi.evictFromGpu();
        inline for (.{ &self.gpu_phone_prefix_v, &self.gpu_phone_prefix_k, &self.gpu_prefix_v, &self.gpu_prefix_k, &self.gpu_work, &self.gpu_mog, &self.gpu_dep, &self.gpu_temp, &self.gpu_cpu }) |slot| {
            if (slot.*) |p| {
                cuda.memory.free(p) catch |err| std.log.warn("voxtream3 gpu free failed: {t}", .{err});
                slot.* = null;
            }
        }
        if (self.cached_prompt_audio_host) |buf| {
            self.gpa.free(buf);
            self.cached_prompt_audio_host = null;
        }
        self.cached_prompt_voice_ptr = 0;
        self.cached_prompt_lang_id = std.math.maxInt(u32);
        self.cached_prompt_len = 0;
        self.cached_prefix_len = 0;
    }

    /// `VramArbiter` eviction callback (`evictFn`) matching `src/serve/vram_arbiter.zig`.
    pub fn evictCallback(ctx: *anyopaque) void {
        const self: *Voxtream3Tts = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.evictFromGpu();
    }

    /// Stages pinned host mirrors on first call and DMAs weights + work buffers onto GPU
    /// under the 22 GiB safety ceiling.
    pub fn ensureOnGpu(self: *Voxtream3Tts) Error!void {
        if (self.isOnGpu()) return;

        const need = self.requiredVramBytes();
        if (self.residency_hook) |hook| {
            _ = hook.acquireFn(hook.ctx, need);
        }

        // Enforce hard card-wide VRAM safety ceiling (`<= 22 GiB`).
        const mem_info = try cuda.memInfo();
        const used_now = mem_info.total - mem_info.free;
        if (used_now + need > self.vram_ceiling_bytes) {
            return error.VramLimitExceeded;
        }

        if (self.pinned_cpu == null or self.host_cpu_tables == null) {
            const raw = try self.gpa.alloc(u8, @intCast(self.cpu_sf.payloadBytes()));
            defer self.gpa.free(raw);
            try self.cpu_sf.readAllPayload(self.io, raw);

            if (self.host_cpu_tables == null) {
                const hbuf = try self.gpa.alloc(u8, @intCast(self.cpu_host_refs.total_bytes));
                errdefer self.gpa.free(hbuf);
                try packCpuHostTables(raw, &self.cpu_sf, &self.cpu_host_refs, hbuf);
                self.host_cpu_tables = hbuf;
            }
            if (self.pinned_cpu == null) {
                const hb = try cuda.memory.allocHost(self.cpu_refs.total_bytes);
                errdefer cuda.memory.freeHost(hb) catch |err| std.log.warn("voxtream3 freeHost cpu errdefer failed: {t}", .{err});
                try packCpuGpuWeights(raw, &self.cpu_sf, &self.cpu_refs, hb);
                self.pinned_cpu = hb;
            }
        }
        if (self.pinned_temp == null) {
            const hb = try cuda.memory.allocHost(self.temp_refs.total_bytes);
            errdefer cuda.memory.freeHost(hb) catch |err| std.log.warn("voxtream3 freeHost temp errdefer failed: {t}", .{err});
            try packTempStack(self.gpa, self.io, &self.manifest.temp_former, &self.temp_refs, hb);
            self.pinned_temp = hb;
        }
        if (self.pinned_dep == null) {
            const hb = try cuda.memory.allocHost(self.dep_refs.total_bytes);
            errdefer cuda.memory.freeHost(hb) catch |err| std.log.warn("voxtream3 freeHost dep errdefer failed: {t}", .{err});
            try packDepStack(self.gpa, self.io, &self.manifest.dep_former, &self.dep_refs, hb);
            self.pinned_dep = hb;
        }
        if (self.pinned_mog == null) {
            const hb = try cuda.memory.allocHost(self.mog_refs.total_bytes);
            errdefer cuda.memory.freeHost(hb) catch |err| std.log.warn("voxtream3 freeHost mog errdefer failed: {t}", .{err});
            try packMogStack(self.gpa, self.io, &self.manifest.mog_head, &self.mog_refs, hb);
            self.pinned_mog = hb;
        }

        errdefer self.evictFromGpu();

        self.gpu_cpu = try uploadPinned(self.pinned_cpu.?, self.stream);
        self.gpu_temp = try uploadPinned(self.pinned_temp.?, self.stream);
        self.gpu_dep = try uploadPinned(self.pinned_dep.?, self.stream);
        self.gpu_mog = try uploadPinned(self.pinned_mog.?, self.stream);
        self.gpu_work = try cuda.memory.alloc(WorkLayout.init(0).total_bytes);
        if (self.stream) |s| try s.synchronize();
        try self.mimi.ensureOnGpu();
    }

    /// Returns a pluggable `audio.TtsBackend` view for `src/serve/audio_http.zig`.
    pub fn asBackend(self: *Voxtream3Tts) audio.TtsBackend {
        return .{
            .ctx = self,
            .model_name = "voxtream3",
            .sample_rate = output_sample_rate,
            .synthesizeFn = backendSynthesize,
            .synthesizeStreamFn = backendSynthesizeStream,
            .warmFn = backendWarm,
        };
    }

    fn backendSynthesizeStream(
        raw_ctx: *anyopaque,
        gpa: Allocator,
        voice: []const u8,
        language: ?[]const u8,
        speed: f32,
        feed: *audio.TextStreamFeed,
        sink: audio.AlignedPcmSink,
        cancel_flag: *const std.atomic.Value(bool),
    ) audio.BackendError!void {
        const self: *Voxtream3Tts = @ptrCast(@alignCast(raw_ctx));
        const seed = self.next_seed.fetchAdd(1, .monotonic);
        const speaking_rate: ?f32 = if (@abs(speed - 1.0) > 0.01)
            std.math.clamp(speed * 4.0, 2.0, 6.0)
        else
            null;
        self.synthesizeStreamWithOptions(gpa, voice, language, feed, sink, cancel_flag, .{
            .seed = seed,
            .speaking_rate = speaking_rate,
        }) catch |err| switch (err) {
            error.Aborted => return error.Aborted,
            error.MissingVoicePrompt => return error.UnsupportedVoice,
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.log.err("voxtream3 stream synthesize failed: {t}", .{err});
                return error.BackendFailed;
            },
        };
    }

    /// True word-in / frame-out continuous streaming synthesis (`#80`):
    /// consumes incremental word chunks from `feed` into a single unbroken
    /// `TempFormer` KV + `MimiDecoder` state, refreshing `phone_former` lazily
    /// from the cached voice prefix (`0..prompt_len-31`) as new words arrive,
    /// and emitting 80 ms PCM frames annotated with exact `spoken_src_end`.
    pub fn synthesizeStreamWithOptions(
        self: *Voxtream3Tts,
        gpa: Allocator,
        voice: []const u8,
        language: ?[]const u8,
        feed: *audio.TextStreamFeed,
        sink: audio.AlignedPcmSink,
        cancel_flag: *const std.atomic.Value(bool),
        opts: SynthesizeOptions,
    ) Error!void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| try c.setCurrent();
        if (cancel_flag.load(.acquire)) return error.Aborted;

        const t_start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const was_on_gpu = self.isOnGpu();
        const prompt = try self.resolveVoice(voice);
        try self.ensureOnGpu();
        const t_after_ensure = std.Io.Clock.awake.now(self.io).nanoseconds;
        defer {
            if (!self.keep_warm_in_vram) self.evictFromGpu();
            if (self.residency_hook) |hook| {
                hook.releaseFn(hook.ctx, self.keep_warm_in_vram);
            }
        }

        const wl = WorkLayout.init(self.gpu_work.?);
        const cpu_host = self.host_cpu_tables.?;
        const prompt_len: u32 = prompt.num_frames + 1;
        if (prompt_len >= 512) return error.SequenceTooLong;

        const lang_str = language orelse "fr";
        const lang_id_cond: u32 = self.manifest.languageId(lang_str);
        const voice_key: usize = @intFromPtr(prompt.audio_tokens.ptr);
        const lang_key: u32 = lang_id_cond;
        try self.ensureVoicePromptAudioCache(gpa, wl, cpu_host, prompt, prompt_len, voice_key);
        const spk_proj_host = self.cached_spk_proj_host;
        const prompt_audio_only = self.cached_prompt_audio_host.?;
        const ph_ptr = &(self.espeak orelse return error.LibraryNotFound);

        // Prompt rows: [BOS] + (prompt_len - 1) * [PROMPT]
        var owned_rows: std.ArrayList(phonemizer.PhoneRow) = .empty;
        defer owned_rows.deinit(gpa);
        var row_src_end: std.ArrayList(u32) = .empty;
        defer row_src_end.deinit(gpa);
        try owned_rows.ensureTotalCapacity(gpa, max_phone_seq);
        try row_src_end.ensureTotalCapacity(gpa, max_phone_seq);

        try owned_rows.append(gpa, .{ phonemizer.root_bos, 0, 0, 0, 0, 0, 0 });
        try row_src_end.append(gpa, 0);
        for (1..prompt_len) |_| {
            try owned_rows.append(gpa, .{ phonemizer.root_prompt, 0, 0, 0, 0, 0, 0 });
            try row_src_end.append(gpa, 0);
        }

        var pending_chunks: std.ArrayList(audio.TextChunk) = .empty;
        defer {
            for (pending_chunks.items) |c| feed.gpa.free(c.text);
            pending_chunks.deinit(gpa);
        }

        var feed_finished = false;
        var eos_appended = false;
        var last_src_end: u32 = 0;
        var total_text_bytes: usize = 0;

        // Wait for the initial word chunk(s) before starting GPU prefill.
        while (owned_rows.items.len == prompt_len and !feed_finished) {
            if (cancel_flag.load(.acquire)) return error.Aborted;
            const st = try feed.drain(gpa, &pending_chunks, true);
            if (st.aborted or cancel_flag.load(.acquire)) return error.Aborted;
            feed_finished = st.finished;
            for (pending_chunks.items) |ch| {
                defer feed.gpa.free(ch.text);
                total_text_bytes += ch.text.len;
                last_src_end = @max(last_src_end, ch.src_end);
                const text_rows = try self.manifest.vocab.encodeText(gpa, ph_ptr, lang_str, ch.text);
                defer gpa.free(text_rows);
                const avail = max_phone_seq - 1 - owned_rows.items.len;
                const keep = @min(text_rows.len, avail);
                try owned_rows.appendSlice(gpa, text_rows[0..keep]);
                for (0..keep) |_| try row_src_end.append(gpa, ch.src_end);
            }
            pending_chunks.clearRetainingCapacity();
        }
        if (owned_rows.items.len == prompt_len) return; // empty text stream

        if (feed_finished and !eos_appended) {
            try owned_rows.append(gpa, .{ phonemizer.root_eos, 0, 0, 0, 0, 0, 0 });
            try row_src_end.append(gpa, last_src_end);
            eos_appended = true;
        }

        const can_cache_prefix = (prompt_len > 31);
        const prefix_len: u32 = if (can_cache_prefix) prompt_len - 31 else 0;

        // Preallocated full phoneme embedding table `[2][max_phone_seq][d_model]` (4 MiB).
        const phone_emb_host = try gpa.alloc(f32, @as(usize, 2) * @as(usize, max_phone_seq) * d_model);
        defer gpa.free(phone_emb_host);
        const phone_in_scratch = try gpa.alloc(f32, @as(usize, 2) * @as(usize, max_phone_seq) * d_model);
        defer gpa.free(phone_in_scratch);
        const phone_out_scratch = try gpa.alloc(f32, @as(usize, 2) * @as(usize, max_phone_seq) * d_model);
        defer gpa.free(phone_out_scratch);

        var phone_runs: u32 = 0;
        var encoded_len: u32 = 0;

        // Helper namespace to refresh `phone_emb_host` for `owned_rows.items`.
        const phone_refresher = struct {
            fn refresh(
                ts: *Voxtream3Tts,
                work: WorkLayout,
                chost: []const u8,
                rows_slice: []const phonemizer.PhoneRow,
                p_len: u32,
                pref_len: u32,
                can_pref: bool,
                v_key: usize,
                l_key: u32,
                in_buf: []f32,
                out_buf: []f32,
                emb_full: []f32,
                runs_out: *u32,
            ) cuda.Error!u32 {
                const total_l: u32 = @intCast(rows_slice.len);
                const p_hit = can_pref and
                    ts.cached_prompt_voice_ptr == v_key and
                    ts.cached_prompt_lang_id == l_key and
                    ts.cached_prefix_len == pref_len and
                    ts.gpu_phone_prefix_k != null and ts.gpu_phone_prefix_v != null;
                const p_start: u32 = if (p_hit) pref_len else 0;
                const p_run: u32 = total_l - p_start;
                const in_slice = in_buf[0 .. @as(usize, 2) * @as(usize, p_run) * d_model];
                @memset(in_slice, 0.0);

                for (0..2) |b| {
                    const lid: u32 = if (b == 0) l_key else 0;
                    for (0..p_run) |ti| {
                        const t = p_start + ti;
                        const dst = in_slice[(b * p_run + ti) * d_model ..][0..d_model];
                        const row = if (b == 0 or t < p_len) rows_slice[t] else phonemizer.PhoneRow{ phonemizer.root_unk, 0, 0, 0, 0, 0, 0 };
                        addBf16Row(dst, chost, ts.cpu_host_refs.phone_emb, row[0], d_model);
                        for (0..6) |attr_idx| {
                            const attr_tok: u32 = @as(u32, row[1 + attr_idx]) + phone_attr_offsets[attr_idx];
                            addBf16Row(dst, chost, ts.cpu_host_refs.phone_attr_emb, attr_tok, d_model);
                        }
                        addBf16Row(dst, chost, ts.cpu_host_refs.lang_emb, lid, d_model);
                    }
                }
                const out_slice = out_buf[0 .. @as(usize, 2) * @as(usize, p_run) * d_model];
                try ts.runPhoneFormer(
                    work,
                    in_slice,
                    total_l,
                    p_start,
                    if (can_pref and !p_hit) pref_len else 0,
                    out_slice,
                );
                for (0..2) |b| {
                    const dst = emb_full[(b * max_phone_seq + p_start) * d_model ..][0 .. p_run * d_model];
                    const src = out_slice[(b * p_run) * d_model ..][0 .. p_run * d_model];
                    @memcpy(dst, src);
                }
                runs_out.* += 1;
                return total_l;
            }
        };

        encoded_len = try phone_refresher.refresh(
            self,
            wl,
            cpu_host,
            owned_rows.items,
            prompt_len,
            prefix_len,
            can_cache_prefix,
            voice_key,
            lang_key,
            phone_in_scratch,
            phone_out_scratch,
            phone_emb_host,
            &phone_runs,
        );
        const t_after_phone = std.Io.Clock.awake.now(self.io).nanoseconds;

        // Prepare prompt tail input for `temp_former` step 0.
        const prefix_hit = can_cache_prefix and
            self.cached_prompt_lang_id == lang_key and
            self.cached_prefix_len == prefix_len and
            self.gpu_prefix_k != null and self.gpu_prefix_v != null;
        const prefill_start: u32 = if (prefix_hit) prefix_len else 0;
        const prefill_len: u32 = prompt_len - prefill_start;

        const temp_in_prefill = try gpa.alloc(f32, @as(usize, 2) * @as(usize, prefill_len) * d_model);
        defer gpa.free(temp_in_prefill);
        for (0..2) |b| {
            for (0..prefill_len) |ti| {
                const t = prefill_start + ti;
                const dst = temp_in_prefill[(b * prefill_len + ti) * d_model ..][0..d_model];
                const pe = phone_emb_host[(b * max_phone_seq + t) * d_model ..][0..d_model];
                const au = prompt_audio_only[(b * prompt_len + t) * d_model ..][0..d_model];
                for (0..d_model) |d| dst[d] = pe[d] + pe[d] + au[d];
            }
        }

        if (prefix_hit) {
            try restorePrefixKv(wl, self.gpu_prefix_k.?, self.gpu_prefix_v.?, prefix_len, self.stream);
        }
        try self.mimi.resetStreaming();

        var state_counter: std.AutoHashMapUnmanaged(u64, u32) = .empty;
        defer state_counter.deinit(gpa);

        var last_h_host: [2 * d_model]f32 = undefined;
        var c0_logits_host: [2 * sem_head_rows]f32 = undefined;
        var step_in_host: [2 * d_model]f32 = undefined;
        var pcm_buf: [mimi_mod.frame_samples]f32 = undefined;

        var t_after_prefill: i96 = t_after_phone;
        var t_first_audio: ?i96 = null;
        var emitted_frames: u32 = 0;
        defer {
            const t_end = std.Io.Clock.awake.now(self.io).nanoseconds;
            const ns_to_ms = struct {
                fn f(a: i96, b: i96) f64 {
                    return if (b > a) @as(f64, @floatFromInt(b - a)) / 1_000_000.0 else 0.0;
                }
            }.f;
            const ttfa_ms = if (t_first_audio) |tfa| ns_to_ms(t_start, tfa) else ns_to_ms(t_start, t_end);
            const ensure_ms = ns_to_ms(t_start, t_after_ensure);
            const phone_ms = ns_to_ms(t_after_ensure, t_after_phone);
            const prefill_ms = ns_to_ms(t_after_phone, t_after_prefill);
            const decode_ms = if (t_first_audio) |tfa| ns_to_ms(t_after_prefill, tfa) else 0.0;
            const total_ms = ns_to_ms(t_start, t_end);
            std.debug.print(
                "[tts-stream] ttfa={d:.1}ms (ensure={d:.1}ms[{s}] phone0={d:.1}ms prefill={d:.1}ms[{s}] first_frames={d:.1}ms) phone_runs={d} frames={d} total={d:.1}ms bytes={d}\n",
                .{
                    ttfa_ms,
                    ensure_ms,
                    if (was_on_gpu) "warm" else "cold",
                    phone_ms,
                    prefill_ms,
                    if (prefix_hit) "hit" else "miss",
                    decode_ms,
                    phone_runs,
                    emitted_frames,
                    total_ms,
                    total_text_bytes,
                },
            );
        }

        const max_steps: u32 = if (opts.max_steps > 0) opts.max_steps else 3750;
        var prng = std.Random.DefaultPrng.init(opts.seed);
        const rng = prng.random();

        var kv_pos: u32 = 0;
        var phone_emb_max_idx: u32 = prompt_len - 1;
        var phone_idx_pair: [2]u32 = .{ prompt_len - 1, prompt_len - 1 };
        var eos_idx: u32 = max_steps;
        var prev_sem_code: u32 = 0;
        var speech_onset_idx: ?u32 = null;
        var last_frame_tokens: [4]u32 = .{ 0, 0, 0, 0 };
        var last_latent_input: [d_model]f32 = @splat(0.0);
        var rate_state: ?SpeakingRateState = if (opts.speaking_rate) |sr| SpeakingRateState.init(sr) else null;

        var step: u32 = 0;
        while (step < max_steps) : (step += 1) {
            if (cancel_flag.load(.acquire)) return error.Aborted;

            // Pull any newly arrived LLM words and lazily refresh `phone_former` when needed.
            if (step > 0 and !eos_appended) {
                // Only block waiting for more words when the pointer is within 2 phonemes of
                // the encoded tail so step 1 emits frame 0 immediately on 1-2 short words (`#80`).
                const need_wait = (phone_emb_max_idx + 2 >= encoded_len) and (owned_rows.items.len == encoded_len);
                const st = try feed.drain(gpa, &pending_chunks, need_wait);
                if (st.aborted or cancel_flag.load(.acquire)) return error.Aborted;
                feed_finished = st.finished;
                for (pending_chunks.items) |ch| {
                    defer feed.gpa.free(ch.text);
                    total_text_bytes += ch.text.len;
                    last_src_end = @max(last_src_end, ch.src_end);
                    const text_rows = try self.manifest.vocab.encodeText(gpa, ph_ptr, lang_str, ch.text);
                    defer gpa.free(text_rows);
                    const avail = max_phone_seq - 1 - owned_rows.items.len;
                    const keep = @min(text_rows.len, avail);
                    try owned_rows.appendSlice(gpa, text_rows[0..keep]);
                    for (0..keep) |_| try row_src_end.append(gpa, ch.src_end);
                }
                pending_chunks.clearRetainingCapacity();

                if ((feed_finished or owned_rows.items.len + 1 >= max_phone_seq) and !eos_appended) {
                    try owned_rows.append(gpa, .{ phonemizer.root_eos, 0, 0, 0, 0, 0, 0 });
                    try row_src_end.append(gpa, last_src_end);
                    eos_appended = true;
                }

                // Lazily refresh `phone_former` only on final EOS or when the audio pointer
                // approaches the end of currently encoded phonemes (8-phoneme lookahead margin).
                const has_new = (owned_rows.items.len > encoded_len);
                if (has_new and (eos_appended or phone_emb_max_idx + 8 >= encoded_len)) {
                    encoded_len = try phone_refresher.refresh(
                        self,
                        wl,
                        cpu_host,
                        owned_rows.items,
                        prompt_len,
                        prefix_len,
                        can_cache_prefix,
                        voice_key,
                        lang_key,
                        phone_in_scratch,
                        phone_out_scratch,
                        phone_emb_host,
                        &phone_runs,
                    );
                }
            }

            const p_bias: f32 = if (step >= 625) 1.0 else 0.0;
            if (step == 0) {
                try self.runTempFormer(wl, temp_in_prefill, prefill_len, prefill_start, prompt_len, 0.0, &last_h_host, &c0_logits_host);
                if (can_cache_prefix and !prefix_hit) {
                    try self.savePrefixKv(wl, prefix_len, lang_key);
                }
                t_after_prefill = std.Io.Clock.awake.now(self.io).nanoseconds;
                kv_pos = prompt_len;
            } else {
                @memset(&step_in_host, 0.0);
                for (0..2) |b| {
                    const dst = step_in_host[b * d_model ..][0..d_model];
                    const p0 = phone_emb_host[(b * max_phone_seq + phone_idx_pair[0]) * d_model ..][0..d_model];
                    const p1 = phone_emb_host[(b * max_phone_seq + phone_idx_pair[1]) * d_model ..][0..d_model];
                    for (0..d_model) |d| dst[d] = p0[d] + p1[d] + last_latent_input[d];
                    for (0..num_embedded_codebooks) |cb| {
                        const tok = last_frame_tokens[cb];
                        addBf16Row(dst, cpu_host, self.cpu_host_refs.audio_emb, @as(u32, @intCast(cb)) * audio_vocab_size + tok, d_model);
                    }
                }
                if (kv_pos >= max_audio_seq) break;
                try self.runTempFormer(wl, &step_in_host, 1, kv_pos, prompt_len, p_bias, &last_h_host, &c0_logits_host);
                kv_pos += 1;
            }

            const sem_sample = sampleSemanticToken(&c0_logits_host, opts, if (rate_state) |*rs| rs else null, rng);
            const c0 = sem_sample.c0;
            const pred_shift = sem_sample.pred_shift;
            if (rate_state) |*rs| rs.record(pred_shift);

            var last_h_spk: [2 * d_model]f32 = last_h_host;
            for (0..d_model) |d| last_h_spk[d] += spk_proj_host[d];

            var ar_tokens: [3]u32 = undefined;
            var acoustic_latent: [mog_latent_dim]f32 = undefined;
            try self.runDepAndMog(
                wl,
                cpu_host,
                &last_h_spk,
                c0,
                opts,
                &ar_tokens,
                &last_latent_input,
                &acoustic_latent,
            );
            last_frame_tokens = .{ c0, ar_tokens[0], ar_tokens[1], ar_tokens[2] };

            if (step >= audio_delay_frames) {
                try self.mimi.decodeFrame(
                    &self.mimi_fns,
                    prev_sem_code,
                    &acoustic_latent,
                    self.mimi_latent_scale,
                    &pcm_buf,
                    null,
                );
                if (speech_onset_idx == null and frameHasSpeech(&pcm_buf)) {
                    speech_onset_idx = step;
                }
                if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                emitted_frames += 1;
                const spoken_end = row_src_end.items[@min(phone_emb_max_idx, row_src_end.items.len - 1)];
                sink.onChunk(sink.ctx, &pcm_buf, output_sample_rate, spoken_end) catch |err| switch (err) {
                    error.Aborted => return error.Aborted,
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.Aborted,
                };
            }
            prev_sem_code = c0;

            const eos_reached = (eos_appended and eos_idx <= step);
            if (!eos_reached) {
                const max_phone_idx: u32 = encoded_len - 1;
                const phone_seq_len: u32 = encoded_len - 1;
                const rule = phoneme_index_map[pred_shift];
                var start: u32 = phone_emb_max_idx + rule.shift;
                var key: u64 = (@as(u64, start) << 32) | @as(u64, start + rule.count);
                if (state_counter.get(key)) |repeats| {
                    const hold: u32 = 4;
                    const spoken_ok = if (speech_onset_idx) |onset| (step >= onset + hold) else false;
                    if (eos_appended and start + 1 >= phone_seq_len and repeats >= hold and spoken_ok) {
                        start += 1;
                        key = (@as(u64, start) << 32) | @as(u64, start + rule.count);
                    } else if (repeats > 25) {
                        start += 1;
                        key = (@as(u64, start) << 32) | @as(u64, start + rule.count);
                    }
                }
                if (eos_appended and start >= phone_seq_len) {
                    const clamped = @min(start, max_phone_idx);
                    phone_idx_pair = .{ clamped, clamped };
                    eos_idx = step;
                } else {
                    const idx0 = @min(start, max_phone_idx);
                    const idx1 = if (rule.count >= 2) @min(start + 1, max_phone_idx) else idx0;
                    phone_idx_pair = .{ idx0, idx1 };
                }
                phone_emb_max_idx = phone_idx_pair[1];
                const gop = try state_counter.getOrPut(gpa, key);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
            if (eos_reached) break;
        }
    }

    fn backendWarm(
        raw_ctx: *anyopaque,
        gpa: Allocator,
        voice: []const u8,
        language: ?[]const u8,
    ) audio.BackendError!void {
        const self: *Voxtream3Tts = @ptrCast(@alignCast(raw_ctx));
        self.warm(gpa, voice, language) catch |err| switch (err) {
            error.MissingVoicePrompt => return error.UnsupportedVoice,
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.log.err("voxtream3 warm failed: {t}", .{err});
                return error.BackendFailed;
            },
        };
    }

    /// Pre-warms GPU weights and `(voice, lang)` speaker prompt KV prefix caches (`#79`)
    /// so the very first spoken turn starts at warm TTFA (`~26 ms`) instead of cold (`~736 ms`).
    pub fn warm(self: *Voxtream3Tts, gpa: Allocator, voice: []const u8, language: ?[]const u8) Error!void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| try c.setCurrent();

        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const was_on_gpu = self.isOnGpu();
        const prompt = try self.resolveVoice(voice);
        const prompt_len: u32 = prompt.num_frames + 1;
        if (prompt_len >= 512) return error.SequenceTooLong;

        const lang_str = language orelse "fr";
        const lang_key: u32 = self.manifest.languageId(lang_str);
        const voice_key: usize = @intFromPtr(prompt.audio_tokens.ptr);
        const prefix_len: u32 = if (prompt_len > 31) prompt_len - 31 else 0;

        const already_warm = was_on_gpu and
            self.cached_prompt_voice_ptr == voice_key and
            self.cached_prompt_audio_host != null and
            self.cached_prompt_len == prompt_len and
            (prefix_len == 0 or (self.cached_prompt_lang_id == lang_key and
                self.cached_prefix_len == prefix_len and
                self.gpu_phone_prefix_k != null and
                self.gpu_prefix_k != null));
        if (already_warm) {
            // Refresh arbiter lease timestamp so warm TTL resets cleanly.
            if (self.residency_hook) |hook| {
                _ = hook.acquireFn(hook.ctx, self.requiredVramBytes());
                hook.releaseFn(hook.ctx, self.keep_warm_in_vram);
            }
            return;
        }

        try self.ensureOnGpu();
        defer {
            if (!self.keep_warm_in_vram) self.evictFromGpu();
            if (self.residency_hook) |hook| {
                hook.releaseFn(hook.ctx, self.keep_warm_in_vram);
            }
        }

        const wl = WorkLayout.init(self.gpu_work.?);
        const cpu_host = self.host_cpu_tables.?;
        try self.ensureVoicePromptAudioCache(gpa, wl, cpu_host, prompt, prompt_len, voice_key);

        if (prefix_len > 0 and (self.cached_prompt_lang_id != lang_key or self.cached_prefix_len != prefix_len or self.gpu_phone_prefix_k == null or self.gpu_prefix_k == null)) {
            const phone_total_len: u32 = prompt_len + 1;
            const phone_in = try gpa.alloc(f32, @as(usize, 2) * @as(usize, phone_total_len) * d_model);
            defer gpa.free(phone_in);
            @memset(phone_in, 0.0);
            for (0..2) |b| {
                const lang_id: u32 = if (b == 0) lang_key else 0;
                for (0..phone_total_len) |t| {
                    const dst = phone_in[(b * phone_total_len + t) * d_model ..][0..d_model];
                    const root_tok: u32 = if (t == 0) phonemizer.root_bos else if (t < prompt_len) phonemizer.root_prompt else if (b == 0) phonemizer.root_eos else phonemizer.root_unk;
                    addBf16Row(dst, cpu_host, self.cpu_host_refs.phone_emb, root_tok, d_model);
                    for (0..6) |attr_idx| {
                        addBf16Row(dst, cpu_host, self.cpu_host_refs.phone_attr_emb, phone_attr_offsets[attr_idx], d_model);
                    }
                    addBf16Row(dst, cpu_host, self.cpu_host_refs.lang_emb, lang_id, d_model);
                }
            }
            const phone_emb = try gpa.alloc(f32, @as(usize, 2) * @as(usize, phone_total_len) * d_model);
            defer gpa.free(phone_emb);
            try self.runPhoneFormer(wl, phone_in, phone_total_len, 0, prefix_len, phone_emb);

            const prompt_audio_only = self.cached_prompt_audio_host.?;
            const temp_in = try gpa.alloc(f32, @as(usize, 2) * @as(usize, prompt_len) * d_model);
            defer gpa.free(temp_in);
            for (0..2) |b| {
                for (0..prompt_len) |t| {
                    const dst = temp_in[(b * prompt_len + t) * d_model ..][0..d_model];
                    const pe = phone_emb[(b * phone_total_len + t) * d_model ..][0..d_model];
                    const au = prompt_audio_only[(b * prompt_len + t) * d_model ..][0..d_model];
                    for (0..d_model) |d| dst[d] = pe[d] + pe[d] + au[d];
                }
            }
            var dummy_h: [2 * d_model]f32 = undefined;
            var dummy_logits: [2 * sem_head_rows]f32 = undefined;
            try self.runTempFormer(wl, temp_in, prompt_len, 0, prompt_len, 0.0, &dummy_h, &dummy_logits);
            try self.savePrefixKv(wl, prefix_len, lang_key);
        }

        const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const ms: f64 = if (t1 > t0) @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0 else 0.0;
        std.debug.print("[tts] warm voice={s} lang={s} was_cold={} elapsed={d:.1}ms\n", .{ voice, lang_str, !was_on_gpu, ms });
    }

    fn backendSynthesize(
        raw_ctx: *anyopaque,
        gpa: Allocator,
        req: audio.SpeechRequest,
        sink: audio.PcmSink,
        cancel_flag: *const std.atomic.Value(bool),
    ) audio.BackendError!void {
        const self: *Voxtream3Tts = @ptrCast(@alignCast(raw_ctx));
        const seed = self.next_seed.fetchAdd(1, .monotonic);
        const speaking_rate: ?f32 = if (@abs(req.speed - 1.0) > 0.01)
            std.math.clamp(req.speed * 4.0, 2.0, 6.0)
        else
            null;
        const defaults: SynthesizeOptions = .{};
        self.synthesizeWithOptions(gpa, req, sink, cancel_flag, .{
            .seed = seed,
            .temperature = req.temperature orelse defaults.temperature,
            .top_p = req.top_p orelse defaults.top_p,
            .cfg_gamma = req.cfg_gamma orelse defaults.cfg_gamma,
            .mog_cfg_gamma = req.mog_cfg_gamma orelse defaults.mog_cfg_gamma,
            .start_retry_frames = 12,
            .start_retry_attempts = 3,
            .start_lead_in_frames = 1,
            .speaking_rate = speaking_rate,
        }) catch |err| switch (err) {
            error.Aborted => return error.Aborted,
            error.MissingVoicePrompt => return error.UnsupportedVoice,
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.log.err("voxtream3 synthesize failed: {t}", .{err});
                return error.BackendFailed;
            },
        };
    }

    /// Synthesizes `req` streaming 80 ms (`1920`-sample @ 24 kHz) PCM chunks into `sink`.
    pub fn synthesizeWithOptions(
        self: *Voxtream3Tts,
        gpa: Allocator,
        req: audio.SpeechRequest,
        sink: audio.PcmSink,
        cancel_flag: *const std.atomic.Value(bool),
        opts: SynthesizeOptions,
    ) Error!void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.cuda_ctx) |c| try c.setCurrent();

        if (cancel_flag.load(.acquire)) return error.Aborted;

        const t_start = std.Io.Clock.awake.now(self.io).nanoseconds;
        const was_on_gpu = self.isOnGpu();
        const prompt = try self.resolveVoice(req.voice);
        try self.ensureOnGpu();
        const t_after_ensure = std.Io.Clock.awake.now(self.io).nanoseconds;
        defer {
            if (!self.keep_warm_in_vram) self.evictFromGpu();
            if (self.residency_hook) |hook| {
                hook.releaseFn(hook.ctx, self.keep_warm_in_vram);
            }
        }

        const wl = WorkLayout.init(self.gpu_work.?);
        const cpu_host = self.host_cpu_tables.?;
        const prompt_len: u32 = prompt.num_frames + 1;
        if (prompt_len >= 512) return error.SequenceTooLong;

        // 1. Build factored phoneme token rows `[2][phone_total_len][7]` (cond + uncond).
        var owned_rows: std.ArrayList(phonemizer.PhoneRow) = .empty;
        defer owned_rows.deinit(gpa);

        const phone_total_len: u32 = blk: {
            if (opts.override_phone_tokens) |ov| {
                const l = opts.override_phone_len;
                if (l == 0 or l > max_phone_seq or ov.len != @as(usize, 2) * @as(usize, l) * phonemizer.num_streams) {
                    return error.InvalidConfig;
                }
                break :blk l;
            }
            // Prompt rows: [BOS] + (prompt_len - 1) * [PROMPT]
            try owned_rows.append(gpa, .{ phonemizer.root_bos, 0, 0, 0, 0, 0, 0 });
            for (1..prompt_len) |_| {
                try owned_rows.append(gpa, .{ phonemizer.root_prompt, 0, 0, 0, 0, 0, 0 });
            }
            const ph_ptr = &(self.espeak orelse return error.LibraryNotFound);
            const lang = req.language orelse "fr";
            const text_rows = try self.manifest.vocab.encodeText(gpa, ph_ptr, lang, req.input);
            defer gpa.free(text_rows);
            const max_text = max_phone_seq - prompt_len - 1;
            const keep = @min(text_rows.len, max_text);
            try owned_rows.appendSlice(gpa, text_rows[0..keep]);
            try owned_rows.append(gpa, .{ phonemizer.root_eos, 0, 0, 0, 0, 0, 0 });
            break :blk @intCast(owned_rows.items.len);
        };
        const t_after_phonemize = std.Io.Clock.awake.now(self.io).nanoseconds;
        const phone_seq_len: u32 = phone_total_len - 1;
        const max_phone_idx: u32 = phone_total_len - 1;

        // 2. Reuse or rebuild cached voice audio-input embeddings & speaker projection FIRST
        // so voice changes invalidate KV prefix caches BEFORE `runPhoneFormer` saves new ones.
        const lang_id_cond: u32 = self.manifest.languageId(req.language orelse "fr");
        const voice_key: usize = @intFromPtr(prompt.audio_tokens.ptr);
        const lang_key: u32 = lang_id_cond;
        try self.ensureVoicePromptAudioCache(gpa, wl, cpu_host, prompt, prompt_len, voice_key);
        const spk_proj_host = self.cached_spk_proj_host;
        const prompt_audio_only = self.cached_prompt_audio_host.?;

        // 3. Embed phoneme rows + language embedding on CPU and run 6L `phone_former` on GPU.
        const can_cache_prefix = (opts.override_phone_tokens == null) and (prompt_len > 31);
        const prefix_len: u32 = if (can_cache_prefix) prompt_len - 31 else 0;
        const phone_prefix_hit = can_cache_prefix and
            self.cached_prompt_voice_ptr == voice_key and
            self.cached_prompt_lang_id == lang_key and
            self.cached_prefix_len == prefix_len and
            self.gpu_phone_prefix_k != null and self.gpu_phone_prefix_v != null;
        const phone_start: u32 = if (phone_prefix_hit) prefix_len else 0;
        const phone_run_len: u32 = phone_total_len - phone_start;

        const phone_in_host = try gpa.alloc(f32, @as(usize, 2) * @as(usize, phone_run_len) * d_model);
        defer gpa.free(phone_in_host);
        @memset(phone_in_host, 0.0);

        for (0..2) |b| {
            const lang_id: u32 = if (b == 0) lang_id_cond else 0;
            for (0..phone_run_len) |ti| {
                const t = phone_start + ti;
                const dst = phone_in_host[(b * phone_run_len + ti) * d_model ..][0..d_model];
                var row: phonemizer.PhoneRow = undefined;
                if (opts.override_phone_tokens) |ov| {
                    const base = (b * phone_total_len + t) * phonemizer.num_streams;
                    for (0..phonemizer.num_streams) |s| row[s] = @intCast(ov[base + s]);
                } else {
                    if (b == 0 or t < prompt_len) {
                        row = owned_rows.items[t];
                    } else {
                        row = .{ phonemizer.root_unk, 0, 0, 0, 0, 0, 0 };
                    }
                }
                addBf16Row(dst, cpu_host, self.cpu_host_refs.phone_emb, row[0], d_model);
                for (0..6) |attr_idx| {
                    const attr_tok: u32 = @as(u32, row[1 + attr_idx]) + phone_attr_offsets[attr_idx];
                    addBf16Row(dst, cpu_host, self.cpu_host_refs.phone_attr_emb, attr_tok, d_model);
                }
                addBf16Row(dst, cpu_host, self.cpu_host_refs.lang_emb, lang_id, d_model);
            }
        }

        const phone_emb_tail = try gpa.alloc(f32, @as(usize, 2) * @as(usize, phone_run_len) * d_model);
        defer gpa.free(phone_emb_tail);
        try self.runPhoneFormer(
            wl,
            phone_in_host,
            phone_total_len,
            phone_start,
            if (can_cache_prefix and !phone_prefix_hit) prefix_len else 0,
            phone_emb_tail,
        );
        const t_after_phone = std.Io.Clock.awake.now(self.io).nanoseconds;

        const phone_emb_host = try gpa.alloc(f32, @as(usize, 2) * @as(usize, phone_total_len) * d_model);
        defer gpa.free(phone_emb_host);
        for (0..2) |b| {
            const dst = phone_emb_host[(b * phone_total_len + phone_start) * d_model ..][0 .. phone_run_len * d_model];
            const src = phone_emb_tail[(b * phone_run_len) * d_model ..][0 .. phone_run_len * d_model];
            @memcpy(dst, src);
        }

        if (opts.trace) |tr| {
            if (tr.phone_emb) |dst| {
                const n = @min(dst.len, phone_emb_host.len);
                @memcpy(dst[0..n], phone_emb_host[0..n]);
            }
        }

        // 4. Assemble prompt input (either full `prompt_len` on miss or only tail `31` frames on exact KV prefix hit!).
        const prefix_hit = can_cache_prefix and
            self.cached_prompt_lang_id == lang_key and
            self.cached_prefix_len == prefix_len and
            self.gpu_prefix_k != null and self.gpu_prefix_v != null;
        const prefill_start: u32 = if (prefix_hit) prefix_len else 0;
        const prefill_len: u32 = prompt_len - prefill_start;

        const temp_in_prefill = try gpa.alloc(f32, @as(usize, 2) * @as(usize, prefill_len) * d_model);
        defer gpa.free(temp_in_prefill);
        for (0..2) |b| {
            for (0..prefill_len) |ti| {
                const t = prefill_start + ti;
                const dst = temp_in_prefill[(b * prefill_len + ti) * d_model ..][0..d_model];
                const pe = phone_emb_host[(b * phone_total_len + t) * d_model ..][0..d_model];
                const au = prompt_audio_only[(b * prompt_len + t) * d_model ..][0..d_model];
                for (0..d_model) |d| dst[d] = pe[d] + pe[d] + au[d];
            }
        }

        const retry_budget: u32 = if (!opts.greedy and opts.trace == null) opts.start_retry_frames else 0;
        const total_attempts: u32 = if (retry_budget > 0 and opts.start_retry_attempts > 1) opts.start_retry_attempts else 1;
        const lead_in_keep: usize = @intCast(opts.start_lead_in_frames);
        const max_steps: u32 = if (opts.max_steps > 0) opts.max_steps else 3750;

        var opening_buf: std.ArrayList([mimi_mod.frame_samples]f32) = .empty;
        defer opening_buf.deinit(gpa);
        var state_counter: std.AutoHashMapUnmanaged(u64, u32) = .empty;
        defer state_counter.deinit(gpa);

        var last_h_host: [2 * d_model]f32 = undefined;
        var c0_logits_host: [2 * sem_head_rows]f32 = undefined;
        var step_in_host: [2 * d_model]f32 = undefined;
        var pcm_buf: [mimi_mod.frame_samples]f32 = undefined;

        // Per-request latency breakdown metrics (`#78`).
        var t_after_prefill: i96 = t_after_phone;
        var t_first_audio: ?i96 = null;
        var first_audio_silent_frames: usize = 0;
        var emitted_frames: u32 = 0;
        var final_attempts: u32 = 0;
        defer if (opts.trace == null) {
            const t_end = std.Io.Clock.awake.now(self.io).nanoseconds;
            const ns_to_ms = struct {
                fn f(a: i96, b: i96) f64 {
                    return if (b > a) @as(f64, @floatFromInt(b - a)) / 1_000_000.0 else 0.0;
                }
            }.f;
            const ttfa_ms = if (t_first_audio) |tfa| ns_to_ms(t_start, tfa) else ns_to_ms(t_start, t_end);
            const ensure_ms = ns_to_ms(t_start, t_after_ensure);
            const phonemize_ms = ns_to_ms(t_after_ensure, t_after_phonemize);
            const phone_ms = ns_to_ms(t_after_phonemize, t_after_phone);
            const prefill_ms = ns_to_ms(t_after_phone, t_after_prefill);
            const decode_to_audio_ms = if (t_first_audio) |tfa| ns_to_ms(t_after_prefill, tfa) else 0.0;
            const total_ms = ns_to_ms(t_start, t_end);
            std.debug.print(
                "[tts] ttfa={d:.1}ms (ensure={d:.1}ms[{s}] phonemize={d:.1}ms phone={d:.1}ms[{s}] prefill={d:.1}ms[{s}] first_frames={d:.1}ms) opening_silent={d} attempts={d} frames={d} total={d:.1}ms bytes={d}\n",
                .{
                    ttfa_ms,
                    ensure_ms,
                    if (was_on_gpu) "warm" else "cold",
                    phonemize_ms,
                    phone_ms,
                    if (phone_prefix_hit) "hit" else "miss",
                    prefill_ms,
                    if (prefix_hit) "hit" else "miss",
                    decode_to_audio_ms,
                    first_audio_silent_frames,
                    final_attempts,
                    emitted_frames,
                    total_ms,
                    req.input.len,
                },
            );
        };

        var attempt: u32 = 0;
        while (attempt < total_attempts) : (attempt += 1) {
            final_attempts = attempt + 1;
            const is_last_attempt = (attempt + 1 == total_attempts);
            const active_retry_budget: u32 = if (retry_budget > 0 and !is_last_attempt) retry_budget else 0;

            // On retry attempts, restore cached prefix KV (now populated from attempt 0!).
            const cur_prefix_hit = prefix_hit or (attempt > 0 and can_cache_prefix and self.gpu_prefix_k != null and self.gpu_prefix_v != null);
            if (cur_prefix_hit) {
                try restorePrefixKv(wl, self.gpu_prefix_k.?, self.gpu_prefix_v.?, prefix_len, self.stream);
            }

            // Reset Mimi streaming state and per-draw autoregressive state.
            try self.mimi.resetStreaming();
            opening_buf.clearRetainingCapacity();
            state_counter.clearRetainingCapacity();

            const draw_seed: u64 = opts.seed +% @as(u64, attempt) *% 1_000_003;
            var prng = std.Random.DefaultPrng.init(draw_seed);
            const rng = prng.random();

            var kv_pos: u32 = 0;
            var phone_emb_max_idx: u32 = prompt_len - 1;
            var phone_idx_pair: [2]u32 = .{ prompt_len - 1, prompt_len - 1 };
            var eos_idx: u32 = max_steps;
            var prev_sem_code: u32 = 0;
            var speech_onset_idx: ?u32 = null;
            var started_stream = (retry_budget == 0);
            var draw_failed_silent = false;
            var last_frame_tokens: [4]u32 = .{ 0, 0, 0, 0 };
            var last_latent_input: [d_model]f32 = @splat(0.0);
            var rate_state: ?SpeakingRateState = if (opts.speaking_rate) |sr| SpeakingRateState.init(sr) else null;

            var step: u32 = 0;
            while (step < max_steps) : (step += 1) {
                if (cancel_flag.load(.acquire)) return error.Aborted;

                // Prompt attention bias applies after 50 s (`625` frames) per `generator.json`.
                const p_bias: f32 = if (step >= 625) 1.0 else 0.0;

                if (step == 0) {
                    const run_prefill_start: u32 = if (cur_prefix_hit) prefix_len else prefill_start;
                    const run_prefill_len: u32 = prompt_len - run_prefill_start;
                    if (run_prefill_start == prefill_start) {
                        try self.runTempFormer(wl, temp_in_prefill, prefill_len, prefill_start, prompt_len, 0.0, &last_h_host, &c0_logits_host);
                    } else {
                        // Retry after cold attempt 0: slice tail `prompt_len - prefix_len` from `temp_in_prefill`.
                        const retry_in = try gpa.alloc(f32, @as(usize, 2) * @as(usize, run_prefill_len) * d_model);
                        defer gpa.free(retry_in);
                        for (0..2) |b| {
                            const src = temp_in_prefill[(b * prefill_len + prefix_len) * d_model ..][0 .. run_prefill_len * d_model];
                            const dst = retry_in[(b * run_prefill_len) * d_model ..][0 .. run_prefill_len * d_model];
                            @memcpy(dst, src);
                        }
                        try self.runTempFormer(wl, retry_in, run_prefill_len, run_prefill_start, prompt_len, 0.0, &last_h_host, &c0_logits_host);
                    }
                    if (can_cache_prefix and !cur_prefix_hit) {
                        try self.savePrefixKv(wl, prefix_len, lang_key);
                    }
                    if (attempt == 0) t_after_prefill = std.Io.Clock.awake.now(self.io).nanoseconds;
                    kv_pos = prompt_len;
                } else {
                    // Assemble single decode input frame `[2, d_model]`.
                    @memset(&step_in_host, 0.0);
                    for (0..2) |b| {
                        const dst = step_in_host[b * d_model ..][0..d_model];
                        const p0 = phone_emb_host[(b * phone_total_len + phone_idx_pair[0]) * d_model ..][0..d_model];
                        const p1 = phone_emb_host[(b * phone_total_len + phone_idx_pair[1]) * d_model ..][0..d_model];
                        for (0..d_model) |d| dst[d] = p0[d] + p1[d] + last_latent_input[d];
                        for (0..num_embedded_codebooks) |cb| {
                            const tok = last_frame_tokens[cb];
                            addBf16Row(dst, cpu_host, self.cpu_host_refs.audio_emb, @as(u32, @intCast(cb)) * audio_vocab_size + tok, d_model);
                        }
                    }
                    // Compact KV cache if nearing `max_audio_seq` (keep prompt + recent tail).
                    if (kv_pos >= max_audio_seq) break;
                    try self.runTempFormer(wl, &step_in_host, 1, kv_pos, prompt_len, p_bias, &last_h_host, &c0_logits_host);
                    kv_pos += 1;
                }

                // Sample semantic token `c0` + phoneme shift state `pred_shift`.
                const sem_sample = sampleSemanticToken(&c0_logits_host, opts, if (rate_state) |*rs| rs else null, rng);
                const c0 = sem_sample.c0;
                const pred_shift = sem_sample.pred_shift;
                if (rate_state) |*rs| rs.record(pred_shift);

                // Add speaker projection to `last_h` -> `last_h_spk`.
                var last_h_spk: [2 * d_model]f32 = last_h_host;
                for (0..d_model) |d| last_h_spk[d] += spk_proj_host[d];

                // Run 2L `dep_former` (3 AR acoustic codebooks) + 3L `mog_head` (remaining 28 codebooks latent).
                var ar_tokens: [3]u32 = undefined;
                var acoustic_latent: [mog_latent_dim]f32 = undefined;
                try self.runDepAndMog(
                    wl,
                    cpu_host,
                    &last_h_spk,
                    c0,
                    opts,
                    &ar_tokens,
                    &last_latent_input,
                    &acoustic_latent,
                );

                last_frame_tokens = .{ c0, ar_tokens[0], ar_tokens[1], ar_tokens[2] };

                // Capture optional step trace entry.
                var trace_slot: ?*StepTrace = null;
                if (opts.trace) |tr| {
                    if (tr.steps_written < tr.steps.len) {
                        const slot = &tr.steps[tr.steps_written];
                        slot.step = step;
                        slot.pred_shift = pred_shift;
                        slot.c0 = c0;
                        slot.ar = ar_tokens;
                        slot.temp_h = last_h_host;
                        slot.c0_logits = c0_logits_host;
                        slot.latent_input = last_latent_input;
                        slot.acoustic_latent = acoustic_latent;
                        slot.has_mimi = false;
                        trace_slot = slot;
                        tr.steps_written += 1;
                    }
                }

                // Decode Mimi frame (respecting `audio_delay_frames = 1`).
                if (step >= audio_delay_frames) {
                    var m_trace: mimi_mod.FrameTrace = .{};
                    if (trace_slot) |slot| {
                        m_trace.emb = &slot.mimi_emb;
                        m_trace.up = &slot.mimi_up;
                        m_trace.tr = &slot.mimi_tr;
                    }
                    try self.mimi.decodeFrame(
                        &self.mimi_fns,
                        prev_sem_code,
                        &acoustic_latent,
                        self.mimi_latent_scale,
                        &pcm_buf,
                        if (trace_slot != null) &m_trace else null,
                    );
                    if (trace_slot) |slot| {
                        slot.has_mimi = true;
                        slot.mimi_pcm = pcm_buf;
                    }
                    const has_speech = frameHasSpeech(&pcm_buf);
                    if (speech_onset_idx == null and has_speech) {
                        speech_onset_idx = step;
                    }
                    if (started_stream) {
                        if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                        emitted_frames += 1;
                        sink.onChunk(sink.ctx, &pcm_buf, output_sample_rate) catch |err| switch (err) {
                            error.Aborted => return error.Aborted,
                            error.OutOfMemory => return error.OutOfMemory,
                            else => return error.Aborted,
                        };
                    } else if (has_speech) {
                        started_stream = true;
                        first_audio_silent_frames = opening_buf.items.len;
                        if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                        const keep_start = if (opening_buf.items.len > lead_in_keep) opening_buf.items.len - lead_in_keep else 0;
                        for (opening_buf.items[keep_start..]) |*held| {
                            emitted_frames += 1;
                            sink.onChunk(sink.ctx, held, output_sample_rate) catch |err| switch (err) {
                                error.Aborted => return error.Aborted,
                                error.OutOfMemory => return error.OutOfMemory,
                                else => return error.Aborted,
                            };
                        }
                        opening_buf.clearRetainingCapacity();
                        emitted_frames += 1;
                        sink.onChunk(sink.ctx, &pcm_buf, output_sample_rate) catch |err| switch (err) {
                            error.Aborted => return error.Aborted,
                            error.OutOfMemory => return error.OutOfMemory,
                            else => return error.Aborted,
                        };
                    } else if (active_retry_budget > 0 and opening_buf.items.len >= active_retry_budget) {
                        draw_failed_silent = true;
                        break;
                    } else {
                        try opening_buf.append(gpa, pcm_buf);
                    }
                }
                prev_sem_code = c0;

                const eos_reached = (eos_idx <= step);
                if (!eos_reached) {
                    const rule = phoneme_index_map[pred_shift];
                    var start: u32 = phone_emb_max_idx + rule.shift;
                    var key: u64 = (@as(u64, start) << 32) | @as(u64, start + rule.count);
                    if (state_counter.get(key)) |repeats| {
                        const hold: u32 = 4; // final_phone_hold_frames
                        const spoken_ok = if (speech_onset_idx) |onset| (step >= onset + hold) else false;
                        if (start + 1 >= phone_seq_len and repeats >= hold and spoken_ok) {
                            start += 1;
                            key = (@as(u64, start) << 32) | @as(u64, start + rule.count);
                        } else if (repeats > 25) {
                            start += 1;
                            key = (@as(u64, start) << 32) | @as(u64, start + rule.count);
                        }
                    }
                    if (start >= phone_seq_len) {
                        const clamped = @min(start, max_phone_idx);
                        phone_idx_pair = .{ clamped, clamped };
                        eos_idx = step;
                    } else {
                        const idx0 = @min(start, max_phone_idx);
                        const idx1 = if (rule.count >= 2) @min(start + 1, max_phone_idx) else idx0;
                        phone_idx_pair = .{ idx0, idx1 };
                    }
                    phone_emb_max_idx = phone_idx_pair[1];
                    const gop = try state_counter.getOrPut(gpa, key);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
                if (eos_reached) break;
            }

            if (started_stream) return;
            if (!draw_failed_silent and is_last_attempt) {
                first_audio_silent_frames = opening_buf.items.len;
                if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                for (opening_buf.items) |*held| {
                    emitted_frames += 1;
                    sink.onChunk(sink.ctx, held, output_sample_rate) catch |err| switch (err) {
                        error.Aborted => return error.Aborted,
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.Aborted,
                    };
                }
                return;
            }
        }
    }

    fn resolveVoice(self: *Voxtream3Tts, requested: []const u8) Error!*const phonemizer.VoicePrompt {
        const name = if (requested.len == 0 or std.mem.eql(u8, requested, "default")) self.default_voice else requested;
        if (self.voices.getPtr(name)) |p| return p;
        // Lazy-load `<voices_dir>/<name>.vxp` if configured.
        if (self.voices_dir) |dir| {
            const path = try self.gpa.print("{s}/{s}.vxp", .{ dir, name });
            defer self.gpa.free(path);
            if (self.registerVoiceFile(name, path)) |_| {
                return self.voices.getPtr(name).?;
            } else |err| {
                std.log.warn("voxtream3 lazy voice load '{s}' failed ({t}); falling back to default voice", .{ name, err });
            }
        }
        // Fallback to default voice if registered.
        if (self.voices.getPtr(self.default_voice)) |p| return p;
        return error.MissingVoicePrompt;
    }

    fn ensureVoicePromptAudioCache(
        self: *Voxtream3Tts,
        gpa: Allocator,
        wl: WorkLayout,
        cpu_host: []const u8,
        prompt: *const phonemizer.VoicePrompt,
        prompt_len: u32,
        voice_key: usize,
    ) Error!void {
        if (self.cached_prompt_voice_ptr == voice_key and self.cached_prompt_audio_host != null and self.cached_prompt_len == prompt_len) {
            return;
        }
        const st = self.stream;
        if (self.cached_prompt_audio_host) |old| self.gpa.free(old);
        self.cached_prompt_audio_host = null;
        if (self.gpu_prefix_k) |p| {
            cuda.memory.free(p) catch |err| std.log.warn("voxtream3 free prefix_k failed: {t}", .{err});
            self.gpu_prefix_k = null;
        }
        if (self.gpu_prefix_v) |p| {
            cuda.memory.free(p) catch |err| std.log.warn("voxtream3 free prefix_v failed: {t}", .{err});
            self.gpu_prefix_v = null;
        }
        if (self.gpu_phone_prefix_k) |p| {
            cuda.memory.free(p) catch |err| std.log.warn("voxtream3 free phone_prefix_k failed: {t}", .{err});
            self.gpu_phone_prefix_k = null;
        }
        if (self.gpu_phone_prefix_v) |p| {
            cuda.memory.free(p) catch |err| std.log.warn("voxtream3 free phone_prefix_v failed: {t}", .{err});
            self.gpu_phone_prefix_v = null;
        }
        self.cached_prompt_lang_id = std.math.maxInt(u32);
        self.cached_prefix_len = 0;

        // Project speaker embedding (`row 0 = spk_emb_proj(spk)`, `row 1 = 0`).
        @memset(&self.cached_spk_proj_host, 0.0);
        try cuda.memory.copyHtoDAsync(wl.spk_in, std.mem.sliceAsBytes(prompt.spk_embedding[0..192]), st);
        try launchMatmulBf16(self.fn_matmul_bf16, wl.spk_in, self.gpu_cpu.? + self.cpu_refs.spk_emb_proj, 0, wl.spk_out, 1, d_model, 192, 0, 0, st);
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(self.cached_spk_proj_host[0..d_model]), wl.spk_out, st);
        if (st) |s| try s.synchronize();

        // Build prompt audio-only embeddings `[2 * prompt_len * d_model]` once per voice (batched `mog_input_proj`!).
        const audio_only = try self.gpa.alloc(f32, @as(usize, 2) * @as(usize, prompt_len) * d_model);
        errdefer self.gpa.free(audio_only);
        @memset(audio_only, 0.0);

        const valid_lats = try gpa.alloc(f32, @as(usize, 2) * @as(usize, prompt_len) * mog_latent_dim);
        defer gpa.free(valid_lats);
        const valid_dst_idx = try gpa.alloc(usize, @as(usize, 2) * @as(usize, prompt_len));
        defer gpa.free(valid_dst_idx);
        var n_valid: usize = 0;

        for (0..2) |b| {
            for (0..prompt_len) |t| {
                const row_idx = b * prompt_len + t;
                const dst = audio_only[row_idx * d_model ..][0..d_model];
                for (0..num_embedded_codebooks) |cb| {
                    const tok = delayedPromptToken(prompt, b, cb, t);
                    addBf16Row(dst, cpu_host, self.cpu_host_refs.audio_emb, @as(u32, @intCast(cb)) * audio_vocab_size + tok, d_model);
                }
                var max_tail_tok: u16 = 0;
                var all_valid = true;
                var lat_sum: [mog_latent_dim]f32 = @splat(0.0);
                for (num_embedded_codebooks..num_codebooks) |cb| {
                    const tok = delayedPromptToken(prompt, b, cb, t);
                    if (tok >= mimi_vocab_size) {
                        all_valid = false;
                        if (tok > max_tail_tok) max_tail_tok = tok;
                    } else if (all_valid) {
                        const cb_row: u32 = @as(u32, @intCast(cb - 1)) * mimi_vocab_size + tok;
                        addBf16Row(&lat_sum, cpu_host, self.cpu_host_refs.mog_codebooks, cb_row, mog_latent_dim);
                    }
                }
                if (all_valid) {
                    @memcpy(valid_lats[n_valid * mog_latent_dim ..][0..mog_latent_dim], &lat_sum);
                    valid_dst_idx[n_valid] = row_idx;
                    n_valid += 1;
                } else {
                    const spec_idx: u32 = @as(u32, max_tail_tok - @as(u16, mimi_vocab_size));
                    addBf16Row(dst, cpu_host, self.cpu_host_refs.mog_input_special, spec_idx, d_model);
                }
            }
        }
        if (n_valid > 0) {
            const proj_all = try gpa.alloc(f32, n_valid * d_model);
            defer gpa.free(proj_all);
            try cuda.memory.copyHtoDAsync(wl.temp_k_tmp, std.mem.sliceAsBytes(valid_lats[0 .. n_valid * mog_latent_dim]), st);
            try launchMatmulBf16(
                self.fn_matmul_bf16,
                wl.temp_k_tmp,
                self.gpu_cpu.? + self.cpu_refs.mog_input_proj_w,
                self.gpu_cpu.? + self.cpu_refs.mog_input_proj_b,
                wl.temp_x,
                @intCast(n_valid),
                d_model,
                mog_latent_dim,
                1,
                0,
                st,
            );
            try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(proj_all), wl.temp_x, st);
            if (st) |s| try s.synchronize();
            for (0..n_valid) |vi| {
                const dst = audio_only[valid_dst_idx[vi] * d_model ..][0..d_model];
                const src = proj_all[vi * d_model ..][0..d_model];
                for (0..d_model) |d| dst[d] += src[d];
            }
        }

        self.cached_prompt_audio_host = audio_only;
        self.cached_prompt_voice_ptr = voice_key;
        self.cached_prompt_len = prompt_len;
    }

    fn runPhoneFormer(
        self: *Voxtream3Tts,
        wl: WorkLayout,
        phone_in: []const f32,
        total_seq_len: u32,
        pos_start: u32,
        save_prefix_len: u32,
        out_host: []f32,
    ) cuda.Error!void {
        const w_cpu = self.gpu_cpu.?;
        const rope_freqs = self.gpu_dep.? + self.dep_refs.rope_freqs;
        const run_len: u32 = total_seq_len - pos_start;
        const rows: u32 = 2 * run_len;
        const st = self.stream;
        try cuda.memory.copyHtoDAsync(wl.phone_x, std.mem.sliceAsBytes(phone_in), st);

        if (save_prefix_len > 0) {
            if (self.gpu_phone_prefix_k) |p| {
                cuda.memory.free(p) catch |err| std.log.warn("voxtream3 free old phone_prefix_k failed: {t}", .{err});
                self.gpu_phone_prefix_k = null;
            }
            if (self.gpu_phone_prefix_v) |p| {
                cuda.memory.free(p) catch |err| std.log.warn("voxtream3 free old phone_prefix_v failed: {t}", .{err});
                self.gpu_phone_prefix_v = null;
            }
            const total_p_bytes: u64 = 6 * 2 * @as(u64, save_prefix_len) * 256 * @sizeOf(f32);
            self.gpu_phone_prefix_k = try cuda.memory.alloc(total_p_bytes);
            self.gpu_phone_prefix_v = try cuda.memory.alloc(total_p_bytes);
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
        const use_prefix_cache = (pos_start > 0);
        // When `use_prefix_cache` is true, assemble full KV `[2, total_seq_len, 256]` (<= 1 MiB)
        // inside `wl.phone_gate` / `wl.phone_up` (16 MiB each, completely unused during attention)
        // so live `wl.temp_k_cache` / `wl.temp_v_cache` are never clobbered during `#80` streaming.
        const kv_k_full = if (use_prefix_cache) wl.phone_gate else wl.phone_k;
        const kv_v_full = if (use_prefix_cache) wl.phone_up else wl.phone_v;

        for (0..6) |li| {
            const lr = self.cpu_refs.phone_layers[li];
            try launchRmsNorm(self.fn_rms_norm, wl.phone_x, w_cpu + lr.attn_norm, wl.phone_norm, rows, d_model, 1.0e-5, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.phone_norm, w_cpu + lr.attn_q, 0, wl.phone_q, rows, d_model, d_model, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.phone_norm, w_cpu + lr.attn_k, 0, wl.phone_k, rows, 256, d_model, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.phone_norm, w_cpu + lr.attn_v, 0, wl.phone_v, rows, 256, d_model, 0, st);

            try launchRope(self.mimi_fns.rope_interleaved, wl.phone_q, rope_freqs, 2, run_len, 8, 128, pos_start, 500000.0, 1, 0, 0, st);
            try launchRope(self.mimi_fns.rope_interleaved, wl.phone_k, rope_freqs, 2, run_len, 2, 128, pos_start, 500000.0, 1, 0, 0, st);

            if (save_prefix_len > 0) {
                const slice_bytes: u64 = @as(u64, save_prefix_len) * 256 * @sizeOf(f32);
                const src_batch_stride: u64 = @as(u64, total_seq_len) * 256 * @sizeOf(f32);
                for (0..2) |b| {
                    const dst_off = (@as(u64, li) * 2 + @as(u64, b)) * slice_bytes;
                    const src_off = @as(u64, b) * src_batch_stride;
                    try cuda.memory.copyDtoDAsync(self.gpu_phone_prefix_k.? + dst_off, wl.phone_k + src_off, slice_bytes, st);
                    try cuda.memory.copyDtoDAsync(self.gpu_phone_prefix_v.? + dst_off, wl.phone_v + src_off, slice_bytes, st);
                }
            }

            if (use_prefix_cache) {
                const pref_bytes: u64 = @as(u64, pos_start) * 256 * @sizeOf(f32);
                const dst_batch_stride: u64 = @as(u64, total_seq_len) * 256 * @sizeOf(f32);
                for (0..2) |b| {
                    const src_off = (@as(u64, li) * 2 + @as(u64, b)) * pref_bytes;
                    const dst_off = @as(u64, b) * dst_batch_stride;
                    try cuda.memory.copyDtoDAsync(kv_k_full + dst_off, self.gpu_phone_prefix_k.? + src_off, pref_bytes, st);
                    try cuda.memory.copyDtoDAsync(kv_v_full + dst_off, self.gpu_phone_prefix_v.? + src_off, pref_bytes, st);
                }
                try launchCopyToKv(self.fn_copy_to_kv, wl.phone_k, kv_k_full, 2, run_len, 256, total_seq_len, pos_start, 0, 0, st);
                try launchCopyToKv(self.fn_copy_to_kv, wl.phone_v, kv_v_full, 2, run_len, 256, total_seq_len, pos_start, 0, 0, st);
            }

            try launchGqa(
                self.mimi_fns.gqa_batched,
                wl.phone_q,
                kv_k_full,
                kv_v_full,
                wl.phone_attn,
                2,
                run_len,
                total_seq_len,
                total_seq_len,
                pos_start,
                phone_look_ahead,
                phone_window_size,
                0,
                0.0,
                8,
                2,
                128,
                scale,
                0,
                0,
                st,
            );

            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.phone_attn, w_cpu + lr.attn_o, 0, wl.phone_norm, rows, d_model, d_model, 0, st);
            try launchAddScale(self.mimi_fns.add_scale, wl.phone_x, wl.phone_norm, 0, rows * d_model, d_model, 0, st);

            try launchRmsNorm(self.fn_rms_norm, wl.phone_x, w_cpu + lr.ffn_norm, wl.phone_norm, rows, d_model, 1.0e-5, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.phone_norm, w_cpu + lr.ffn_gate, 0, wl.phone_gate, rows, ffn_dim, d_model, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.phone_norm, w_cpu + lr.ffn_up, 0, wl.phone_up, rows, ffn_dim, d_model, 0, st);
            try launchGatedAct(self.fn_gated_act, wl.phone_gate, wl.phone_up, wl.phone_gate, rows * ffn_dim, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.phone_gate, w_cpu + lr.ffn_down, 0, wl.phone_norm, rows, d_model, ffn_dim, 0, st);
            try launchAddScale(self.mimi_fns.add_scale, wl.phone_x, wl.phone_norm, 0, rows * d_model, d_model, 0, st);
        }

        try launchRmsNorm(self.fn_rms_norm, wl.phone_x, w_cpu + self.cpu_refs.phone_norm, wl.phone_norm, rows, d_model, 1.0e-5, 0, st);
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(out_host), wl.phone_norm, st);
        if (st) |s| try s.synchronize();
    }

    fn enqueueTempFormerOps(
        self: *const Voxtream3Tts,
        wl: WorkLayout,
        seq_len: u32,
        pos_start: u32,
        prompt_len: u32,
        prompt_bias: f32,
        use_dev_params: bool,
        st: ?cuda.Stream,
    ) cuda.Error!void {
        const w_t = self.gpu_temp.?;
        const rope_freqs = w_t + self.temp_refs.rope_freqs;
        const rows: u32 = 2 * seq_len;
        const kv_len: u32 = pos_start + seq_len;
        const kv_layer_stride: u64 = 2 * @as(u64, max_audio_seq) * 256 * @sizeOf(f32);
        const scale: f32 = 1.0 / @sqrt(@as(f32, 64.0));
        const params_ptr: DevicePtr = if (use_dev_params) wl.temp_step_params else 0;
        const dev_pos_flag: u32 = if (use_dev_params) 1 else 0;
        const gqa_dev_mode: u32 = if (use_dev_params) 2 else 0;
        const fn_temp_lin = if (temp_former_q4_0) self.fn_matmul_q40_dp4a else self.fn_matmul_q80_dp4a;

        for (0..12) |li| {
            const lr = self.temp_refs.layers[li];
            const k_cache = wl.temp_k_cache + @as(u64, li) * kv_layer_stride;
            const v_cache = wl.temp_v_cache + @as(u64, li) * kv_layer_stride;

            try launchRmsNorm(self.fn_rms_norm, wl.temp_x, w_t + lr.attn_norm, wl.temp_norm, rows, d_model, 1.0e-5, 0, st);
            try launchMatmulQ80(fn_temp_lin, wl.temp_norm, w_t + lr.attn_q, 0, wl.temp_q, rows, d_model, d_model, 0, st);
            try launchMatmulQ80(fn_temp_lin, wl.temp_norm, w_t + lr.attn_k, 0, wl.temp_k_tmp, rows, 256, d_model, 0, st);
            try launchMatmulQ80(fn_temp_lin, wl.temp_norm, w_t + lr.attn_v, 0, wl.temp_v_tmp, rows, 256, d_model, 0, st);

            try launchRope(self.mimi_fns.rope_interleaved, wl.temp_q, rope_freqs, 2, seq_len, 16, 64, pos_start, 500000.0, 1, params_ptr, dev_pos_flag, st);
            try launchRope(self.mimi_fns.rope_interleaved, wl.temp_k_tmp, rope_freqs, 2, seq_len, 4, 64, pos_start, 500000.0, 1, params_ptr, dev_pos_flag, st);

            try launchCopyToKv(self.fn_copy_to_kv, wl.temp_k_tmp, k_cache, 2, seq_len, 256, max_audio_seq, pos_start, params_ptr, dev_pos_flag, st);
            try launchCopyToKv(self.fn_copy_to_kv, wl.temp_v_tmp, v_cache, 2, seq_len, 256, max_audio_seq, pos_start, params_ptr, dev_pos_flag, st);

            try launchGqa(
                self.mimi_fns.gqa_batched,
                wl.temp_q,
                k_cache,
                v_cache,
                wl.temp_attn,
                2,
                seq_len,
                kv_len,
                max_audio_seq,
                pos_start,
                0,
                audio_window_size,
                prompt_len,
                prompt_bias,
                16,
                4,
                64,
                scale,
                params_ptr,
                gqa_dev_mode,
                st,
            );

            try launchMatmulQ80(fn_temp_lin, wl.temp_attn, w_t + lr.attn_o, 0, wl.temp_norm, rows, d_model, d_model, 0, st);
            try launchAddScale(self.mimi_fns.add_scale, wl.temp_x, wl.temp_norm, 0, rows * d_model, d_model, 0, st);

            try launchRmsNorm(self.fn_rms_norm, wl.temp_x, w_t + lr.ffn_norm, wl.temp_norm, rows, d_model, 1.0e-5, 0, st);
            try launchMatmulQ80(fn_temp_lin, wl.temp_norm, w_t + lr.ffn_gate, 0, wl.temp_gate, rows, ffn_dim, d_model, 0, st);
            try launchMatmulQ80(fn_temp_lin, wl.temp_norm, w_t + lr.ffn_up, 0, wl.temp_up, rows, ffn_dim, d_model, 0, st);
            try launchGatedAct(self.fn_gated_act, wl.temp_gate, wl.temp_up, wl.temp_gate, rows * ffn_dim, 0, st);
            try launchMatmulQ80(fn_temp_lin, wl.temp_gate, w_t + lr.ffn_down, 0, wl.temp_norm, rows, d_model, ffn_dim, 0, st);
            try launchAddScale(self.mimi_fns.add_scale, wl.temp_x, wl.temp_norm, 0, rows * d_model, d_model, 0, st);
        }

        // For `seq_len == 1`, `wl.temp_x` already holds `[2, d_model]` contiguously (skip DtoD gather).
        const norm_in = if (seq_len == 1) wl.temp_x else blk: {
            const row_bytes: u64 = @as(u64, d_model) * @sizeOf(f32);
            try cuda.memory.copyDtoDAsync(wl.mog_tmp, wl.temp_x + @as(u64, seq_len - 1) * row_bytes, row_bytes, st);
            try cuda.memory.copyDtoDAsync(wl.mog_tmp + row_bytes, wl.temp_x + @as(u64, 2 * seq_len - 1) * row_bytes, row_bytes, st);
            break :blk wl.mog_tmp;
        };

        try launchRmsNorm(self.fn_rms_norm, norm_in, w_t + self.temp_refs.output_norm, wl.mog_norm, 2, d_model, 1.0e-5, 0, st);
        try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.mog_norm, w_t + self.temp_refs.sem_head, 0, wl.sem_logits, 2, sem_head_rows, d_model, 0, st);
    }

    fn runTempFormer(
        self: *Voxtream3Tts,
        wl: WorkLayout,
        inp_host: []const f32,
        seq_len: u32,
        pos_start: u32,
        prompt_len: u32,
        prompt_bias: f32,
        last_h_out: *[2 * d_model]f32,
        c0_logits_out: *[2 * sem_head_rows]f32,
    ) cuda.Error!void {
        const st = self.stream;
        try cuda.memory.copyHtoDAsync(wl.temp_x, std.mem.sliceAsBytes(inp_host), st);

        if (seq_len == 1 and self.use_cuda_graphs and st != null) {
            const s = st.?;
            var step_params = [4]u32{ pos_start, prompt_len, @bitCast(prompt_bias), 0 };
            try cuda.memory.copyHtoDAsync(wl.temp_step_params, std.mem.sliceAsBytes(&step_params), st);
            if (self.graph_temp_decode == null) {
                try s.beginCapture(.thread_local);
                self.enqueueTempFormerOps(wl, 1, 0, 0, 0.0, true, st) catch |err| {
                    const partial = s.endCapture() catch return err;
                    partial.destroy() catch |derr| std.log.warn("voxtream3 destroy partial temp graph failed: {t}", .{derr});
                    return err;
                };
                const graph = try s.endCapture();
                defer graph.destroy() catch |derr| std.log.warn("voxtream3 destroy temp graph failed: {t}", .{derr});
                self.graph_temp_decode = try graph.instantiate(.{});
            }
            try self.graph_temp_decode.?.launch(st);
        } else {
            try self.enqueueTempFormerOps(wl, seq_len, pos_start, prompt_len, prompt_bias, false, st);
        }

        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(last_h_out), wl.mog_norm, st);
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(c0_logits_out), wl.sem_logits, st);
        if (st) |s| try s.synchronize();
    }

    fn enqueueDepLevelOps(
        self: *const Voxtream3Tts,
        wl: WorkLayout,
        level: usize,
        curr_pos: u32,
        st: ?cuda.Stream,
    ) cuda.Error!void {
        const w_d = self.gpu_dep.?;
        const w_cpu = self.gpu_cpu.?;
        const rope_freqs = w_d + self.dep_refs.rope_freqs;
        const kv_layer_stride: u64 = 2 * 8 * 256 * @sizeOf(f32);
        const scale: f32 = 1.0 / @sqrt(@as(f32, 128.0));
        const seq_len: u32 = if (level == 0) 2 else 1;
        const rows: u32 = 2 * seq_len;
        const kv_len: u32 = curr_pos + seq_len;

        for (0..2) |li| {
            const lr = self.dep_refs.layers[li];
            const k_cache = wl.dep_k_cache + @as(u64, li) * kv_layer_stride;
            const v_cache = wl.dep_v_cache + @as(u64, li) * kv_layer_stride;

            try launchRmsNorm(self.fn_rms_norm, wl.dep_x, w_d + lr.attn_norm, wl.dep_norm, rows, d_model, 1.0e-5, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.dep_norm, w_d + lr.attn_q, 0, wl.dep_q, rows, d_model, d_model, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.dep_norm, w_d + lr.attn_k, 0, wl.dep_k_tmp, rows, 256, d_model, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.dep_norm, w_d + lr.attn_v, 0, wl.dep_v_tmp, rows, 256, d_model, 0, st);

            try launchRope(self.mimi_fns.rope_interleaved, wl.dep_q, rope_freqs, 2, seq_len, 8, 128, curr_pos, 500000.0, 1, 0, 0, st);
            try launchRope(self.mimi_fns.rope_interleaved, wl.dep_k_tmp, rope_freqs, 2, seq_len, 2, 128, curr_pos, 500000.0, 1, 0, 0, st);

            try launchCopyToKv(self.fn_copy_to_kv, wl.dep_k_tmp, k_cache, 2, seq_len, 256, 8, curr_pos, 0, 0, st);
            try launchCopyToKv(self.fn_copy_to_kv, wl.dep_v_tmp, v_cache, 2, seq_len, 256, 8, curr_pos, 0, 0, st);

            try launchGqa(self.mimi_fns.gqa_batched, wl.dep_q, k_cache, v_cache, wl.dep_attn, 2, seq_len, kv_len, 8, curr_pos, 0, 0, 0, 0.0, 8, 2, 128, scale, 0, 0, st);

            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.dep_attn, w_d + lr.attn_o, 0, wl.dep_norm, rows, d_model, d_model, 0, st);
            try launchAddScale(self.mimi_fns.add_scale, wl.dep_x, wl.dep_norm, 0, rows * d_model, d_model, 0, st);

            try launchRmsNorm(self.fn_rms_norm, wl.dep_x, w_d + lr.ffn_norm, wl.dep_norm, rows, d_model, 1.0e-5, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.dep_norm, w_d + lr.ffn_gate, 0, wl.dep_gate, rows, ffn_dim, d_model, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.dep_norm, w_d + lr.ffn_up, 0, wl.dep_up, rows, ffn_dim, d_model, 0, st);
            try launchGatedAct(self.fn_gated_act, wl.dep_gate, wl.dep_up, wl.dep_gate, rows * ffn_dim, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.dep_gate, w_d + lr.ffn_down, 0, wl.dep_norm, rows, d_model, ffn_dim, 0, st);
            try launchAddScale(self.mimi_fns.add_scale, wl.dep_x, wl.dep_norm, 0, rows * d_model, d_model, 0, st);
        }

        const norm_in = if (seq_len == 1) wl.dep_x else blk: {
            const row_bytes: u64 = @as(u64, d_model) * @sizeOf(f32);
            try cuda.memory.copyDtoDAsync(wl.mog_tmp, wl.dep_x + @as(u64, seq_len - 1) * row_bytes, row_bytes, st);
            try cuda.memory.copyDtoDAsync(wl.mog_tmp + row_bytes, wl.dep_x + @as(u64, 2 * seq_len - 1) * row_bytes, row_bytes, st);
            break :blk wl.mog_tmp;
        };
        try launchRmsNorm(self.fn_rms_norm, norm_in, w_d + self.dep_refs.output_norm, wl.mog_norm, 2, d_model, 1.0e-5, 0, st);

        // AR head matmul: `mog_ar_head[level]` is BF16 [1024, 2050] -> `trans = 1`.
        const ar_w_off = self.cpu_refs.mog_ar_head + @as(u64, level) * @as(u64, d_model) * @as(u64, audio_vocab_size) * 2;
        try launchMatmulBf16(self.fn_matmul_bf16, wl.mog_norm, w_cpu + ar_w_off, 0, wl.ar_logits, 2, audio_vocab_size, d_model, 0, 1, st);
    }

    fn enqueueMogMlpOps(self: *const Voxtream3Tts, wl: WorkLayout, st: ?cuda.Stream) cuda.Error!void {
        const w_cpu = self.gpu_cpu.?;
        const w_mog = self.gpu_mog.?;

        try launchMatmulBf16(self.fn_matmul_bf16, wl.mog_tmp, w_cpu + self.cpu_refs.mog_temp_proj, 0, wl.mog_norm, 2, d_model, d_model, 0, 0, st);
        try launchAddScale(self.mimi_fns.add_scale, wl.mog_x, wl.mog_norm, 0, 2 * d_model, d_model, 0, st);

        try launchMatmulBf16(self.fn_matmul_bf16, wl.mog_lat_in, w_cpu + self.cpu_refs.mog_prefix_proj, 0, wl.mog_lat_out, 1, d_model, mog_latent_dim, 0, 0, st);
        // Add `mog_prefix_proj(prefix)` and `mog_step_embedding` to BOTH batch rows.
        try launchAddScale(self.mimi_fns.add_scale, wl.mog_x, wl.mog_lat_out, 0, d_model, d_model, 0, st);
        try launchAddScale(self.mimi_fns.add_scale, wl.mog_x + @as(u64, d_model) * 4, wl.mog_lat_out, 0, d_model, d_model, 0, st);
        try launchAddScale(self.mimi_fns.add_scale, wl.mog_x, w_cpu + self.cpu_refs.mog_step_emb, 0, d_model, d_model, 0, st);
        try launchAddScale(self.mimi_fns.add_scale, wl.mog_x + @as(u64, d_model) * 4, w_cpu + self.cpu_refs.mog_step_emb, 0, d_model, d_model, 0, st);

        // 3-layer Gemma2 MLP (`mog_head-q8_0.gguf`, norm weights already include `1.0 + w` -> `unit_offset = 0`).
        for (0..3) |li| {
            const ml = self.mog_refs.layers[li];
            try launchRmsNorm(self.fn_rms_norm, wl.mog_x, w_mog + ml.ffn_norm, wl.mog_norm, 2, d_model, 1.0e-6, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.mog_norm, w_mog + ml.ffn_gate, 0, wl.mog_gate, 2, ffn_dim, d_model, 0, st);
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.mog_norm, w_mog + ml.ffn_up, 0, wl.mog_up, 2, ffn_dim, d_model, 0, st);
            try launchGatedAct(self.fn_gated_act, wl.mog_gate, wl.mog_up, wl.mog_gate, 2 * ffn_dim, 1, st); // GeGLU tanh
            try launchMatmulQ80(self.fn_matmul_q80_dp4a, wl.mog_gate, w_mog + ml.ffn_down, 0, wl.mog_down, 2, d_model, ffn_dim, 0, st);
            try launchRmsNorm(self.fn_rms_norm, wl.mog_down, w_mog + ml.post_ffw_norm, wl.mog_norm, 2, d_model, 1.0e-6, 0, st);
            try launchAddScale(self.mimi_fns.add_scale, wl.mog_x, wl.mog_norm, 0, 2 * d_model, d_model, 0, st);
        }
        try launchRmsNorm(self.fn_rms_norm, wl.mog_x, w_mog + self.mog_refs.output_norm, wl.mog_norm, 2, d_model, 1.0e-6, 0, st);
    }

    fn enqueueMogProjOps(self: *const Voxtream3Tts, wl: WorkLayout, st: ?cuda.Stream) cuda.Error!void {
        const w_cpu = self.gpu_cpu.?;
        try launchMatmulBf16(self.fn_matmul_bf16, wl.mog_h_cfg, w_cpu + self.cpu_refs.mog_proj_logits, 0, wl.mog_logits, 1, mog_num_components, d_model, 0, 0, st);
        try launchMatmulBf16(self.fn_matmul_bf16, wl.mog_h_cfg, w_cpu + self.cpu_refs.mog_proj_mu_res, 0, wl.mog_mu_res, 1, mog_latent_dim, d_model, 0, 0, st);
        try launchMatmulBf16(self.fn_matmul_bf16, wl.mog_h_cfg, w_cpu + self.cpu_refs.mog_proj_log_std, 0, wl.mog_log_std, 1, 1, d_model, 0, 0, st);
    }

    fn runDepAndMog(
        self: *Voxtream3Tts,
        wl: WorkLayout,
        cpu_host: []const u8,
        last_h_spk: *const [2 * d_model]f32,
        c0: u32,
        opts: SynthesizeOptions,
        ar_out: *[3]u32,
        latent_input_out: *[d_model]f32,
        acoustic_latent_out: *[mog_latent_dim]f32,
    ) cuda.Error!void {
        const w_cpu = self.gpu_cpu.?;
        const st = self.stream;

        var prefix: [mog_latent_dim]f32 = @splat(0.0);
        var dep_h_last: [2 * d_model]f32 = undefined;
        var ar_logits_host: [2 * audio_vocab_size]f32 = undefined;

        var curr_pos: u32 = 0;
        for (0..mog_ar_levels) |level| {
            const seq_len: u32 = if (level == 0) 2 else 1;

            if (level == 0) {
                var dep_in: [4 * d_model]f32 = @splat(0.0);
                // Batch 0: [last_h_spk[0], c0_embed], Batch 1: [last_h_spk[1], c0_embed]
                @memcpy(dep_in[0..d_model], last_h_spk[0..d_model]);
                addBf16Row(dep_in[d_model .. 2 * d_model], cpu_host, self.cpu_host_refs.audio_emb, c0, d_model);
                @memcpy(dep_in[2 * d_model .. 3 * d_model], last_h_spk[d_model .. 2 * d_model]);
                @memcpy(dep_in[3 * d_model .. 4 * d_model], dep_in[d_model .. 2 * d_model]);
                try cuda.memory.copyHtoDAsync(wl.dep_x, std.mem.sliceAsBytes(&dep_in), st);
            } else {
                var dep_in: [2 * d_model]f32 = @splat(0.0);
                const tok_prev = ar_out[level - 1];
                addBf16Row(dep_in[0..d_model], cpu_host, self.cpu_host_refs.audio_emb, @as(u32, @intCast(level)) * audio_vocab_size + tok_prev, d_model);
                @memcpy(dep_in[d_model .. 2 * d_model], dep_in[0..d_model]);
                try cuda.memory.copyHtoDAsync(wl.dep_x, std.mem.sliceAsBytes(&dep_in), st);
            }

            if (self.use_cuda_graphs and st != null) {
                const s = st.?;
                if (self.graph_dep[level] == null) {
                    try s.beginCapture(.thread_local);
                    self.enqueueDepLevelOps(wl, level, curr_pos, st) catch |err| {
                        const partial = s.endCapture() catch return err;
                        partial.destroy() catch |derr| std.log.warn("voxtream3 destroy partial dep graph failed: {t}", .{derr});
                        return err;
                    };
                    const graph = try s.endCapture();
                    defer graph.destroy() catch |derr| std.log.warn("voxtream3 destroy dep graph failed: {t}", .{derr});
                    self.graph_dep[level] = try graph.instantiate(.{});
                }
                try self.graph_dep[level].?.launch(st);
            } else {
                try self.enqueueDepLevelOps(wl, level, curr_pos, st);
            }
            curr_pos += seq_len;

            try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&ar_logits_host), wl.ar_logits, st);
            if (level + 1 == mog_ar_levels) {
                try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&dep_h_last), wl.mog_norm, st);
            }
            if (st) |s| try s.synchronize();

            // Greedy acoustic token with CFG (`cfg_ac_gamma`) over `0..2048`.
            var best_tok: u32 = 0;
            var best_val: f32 = -1.0e30;
            for (0..mimi_vocab_size) |k| {
                const l0 = ar_logits_host[k];
                const l1 = ar_logits_host[audio_vocab_size + k];
                const v = l0 * opts.cfg_ac_gamma + (1.0 - opts.cfg_ac_gamma) * l1;
                if (v > best_val) {
                    best_val = v;
                    best_tok = @intCast(k);
                }
            }
            ar_out[level] = best_tok;
            addBf16Row(&prefix, cpu_host, self.cpu_host_refs.mog_codebooks, @as(u32, @intCast(level)) * mimi_vocab_size + best_tok, mog_latent_dim);
        }

        // Assemble MoG input and run 3-layer Gemma2 MLP (captured into `graph_mog_mlp`).
        try cuda.memory.copyHtoDAsync(wl.mog_x, std.mem.sliceAsBytes(&dep_h_last), st);
        try cuda.memory.copyHtoDAsync(wl.mog_tmp, std.mem.sliceAsBytes(last_h_spk), st);
        try cuda.memory.copyHtoDAsync(wl.mog_lat_in, std.mem.sliceAsBytes(&prefix), st);

        if (self.use_cuda_graphs and st != null) {
            const s = st.?;
            if (self.graph_mog_mlp == null) {
                try s.beginCapture(.thread_local);
                self.enqueueMogMlpOps(wl, st) catch |err| {
                    const partial = s.endCapture() catch return err;
                    partial.destroy() catch |derr| std.log.warn("voxtream3 destroy partial mog_mlp graph failed: {t}", .{derr});
                    return err;
                };
                const graph = try s.endCapture();
                defer graph.destroy() catch |derr| std.log.warn("voxtream3 destroy mog_mlp graph failed: {t}", .{derr});
                self.graph_mog_mlp = try graph.instantiate(.{});
            }
            try self.graph_mog_mlp.?.launch(st);
        } else {
            try self.enqueueMogMlpOps(wl, st);
        }

        // Apply MoG CFG: `h = h_uncond + mog_cfg_gamma * (h_cond - h_uncond)`
        var mh_both: [2 * d_model]f32 = undefined;
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&mh_both), wl.mog_norm, st);
        if (st) |s| try s.synchronize();
        var mh_cfg: [d_model]f32 = undefined;
        for (0..d_model) |d| {
            const hc = mh_both[d];
            const hu = mh_both[d_model + d];
            mh_cfg[d] = hu + opts.mog_cfg_gamma * (hc - hu);
        }
        try cuda.memory.copyHtoDAsync(wl.mog_h_cfg, std.mem.sliceAsBytes(&mh_cfg), st);

        // Predict mixture component logits, log_std, mu_res (captured into `graph_mog_proj`).
        if (self.use_cuda_graphs and st != null) {
            const s = st.?;
            if (self.graph_mog_proj == null) {
                try s.beginCapture(.thread_local);
                self.enqueueMogProjOps(wl, st) catch |err| {
                    const partial = s.endCapture() catch return err;
                    partial.destroy() catch |derr| std.log.warn("voxtream3 destroy partial mog_proj graph failed: {t}", .{derr});
                    return err;
                };
                const graph = try s.endCapture();
                defer graph.destroy() catch |derr| std.log.warn("voxtream3 destroy mog_proj graph failed: {t}", .{derr});
                self.graph_mog_proj = try graph.instantiate(.{});
            }
            try self.graph_mog_proj.?.launch(st);
        } else {
            try self.enqueueMogProjOps(wl, st);
        }

        var mog_logits_h: [mog_num_components]f32 = undefined;
        var mu_res_h: [mog_latent_dim]f32 = undefined;
        var log_std_arr: [1]f32 = undefined;
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&mog_logits_h), wl.mog_logits, st);
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&mu_res_h), wl.mog_mu_res, st);
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&log_std_arr), wl.mog_log_std, st);
        if (st) |s| try s.synchronize();

        var best_comp: u32 = 0;
        var best_comp_v: f32 = -1.0e30;
        for (0..mog_num_components) |c| {
            if (mog_logits_h[c] > best_comp_v) {
                best_comp_v = mog_logits_h[c];
                best_comp = @intCast(c);
            }
        }
        const sigma: f32 = @exp(@max(log_std_arr[0], -4.0));

        // Component mean: `mus = proj_mus_q8[idx] @ h` (`[64]`), `mean = low_mat_q8[idx] @ mus` (`[256]`).
        const pm_vals = w_cpu + self.cpu_refs.mog_proj_mus_q8 + @as(u64, best_comp) * mog_low_rank * d_model;
        const pm_scales = w_cpu + self.cpu_refs.mog_proj_mus_scale + @as(u64, best_comp) * mog_low_rank * (d_model / 32) * 2;
        try launchMatmulSplitQ8(self.fn_matmul_split_q8, wl.mog_h_cfg, pm_vals, pm_scales, wl.mog_mus, mog_low_rank, d_model, st);

        const lm_vals = w_cpu + self.cpu_refs.mog_low_mat_q8 + @as(u64, best_comp) * mog_latent_dim * mog_low_rank;
        const lm_scales = w_cpu + self.cpu_refs.mog_low_mat_scale + @as(u64, best_comp) * mog_latent_dim * (mog_low_rank / 32) * 2;
        try launchMatmulSplitQ8(self.fn_matmul_split_q8, wl.mog_mus, lm_vals, lm_scales, wl.mog_mean, mog_latent_dim, mog_low_rank, st);

        var mean_h: [mog_latent_dim]f32 = undefined;
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&mean_h), wl.mog_mean, st);
        if (st) |s| try s.synchronize();

        var z_h: [mog_latent_dim]f32 = undefined;
        for (0..mog_latent_dim) |d| {
            z_h[d] = sigma * mean_h[d] + mu_res_h[d];
            acoustic_latent_out[d] = prefix[d] + z_h[d];
        }
        try self.runMogInputProj(wl, &z_h, latent_input_out);
    }

    fn savePrefixKv(self: *Voxtream3Tts, wl: WorkLayout, prefix_len: u32, lang_id: u32) cuda.Error!void {
        if (self.gpu_prefix_k) |p| {
            cuda.memory.free(p) catch |err| std.log.warn("voxtream3 free old prefix_k failed: {t}", .{err});
            self.gpu_prefix_k = null;
        }
        if (self.gpu_prefix_v) |p| {
            cuda.memory.free(p) catch |err| std.log.warn("voxtream3 free old prefix_v failed: {t}", .{err});
            self.gpu_prefix_v = null;
        }
        const slice_bytes: u64 = @as(u64, prefix_len) * 256 * @sizeOf(f32);
        const total_bytes: u64 = 12 * 2 * slice_bytes;
        const pk = try cuda.memory.alloc(total_bytes);
        errdefer cuda.memory.free(pk) catch |err| std.log.warn("voxtream3 errdefer free prefix_k failed: {t}", .{err});
        const pv = try cuda.memory.alloc(total_bytes);
        errdefer cuda.memory.free(pv) catch |err| std.log.warn("voxtream3 errdefer free prefix_v failed: {t}", .{err});

        const src_layer_stride: u64 = 2 * @as(u64, max_audio_seq) * 256 * @sizeOf(f32);
        const src_batch_stride: u64 = @as(u64, max_audio_seq) * 256 * @sizeOf(f32);
        for (0..12) |li| {
            for (0..2) |b| {
                const src_off = @as(u64, li) * src_layer_stride + @as(u64, b) * src_batch_stride;
                const dst_off = (@as(u64, li) * 2 + @as(u64, b)) * slice_bytes;
                try cuda.memory.copyDtoDAsync(pk + dst_off, wl.temp_k_cache + src_off, slice_bytes, self.stream);
                try cuda.memory.copyDtoDAsync(pv + dst_off, wl.temp_v_cache + src_off, slice_bytes, self.stream);
            }
        }
        self.gpu_prefix_k = pk;
        self.gpu_prefix_v = pv;
        self.cached_prefix_len = prefix_len;
        self.cached_prompt_lang_id = lang_id;
    }

    fn runMogInputProj(
        self: *Voxtream3Tts,
        wl: WorkLayout,
        latent: *const [mog_latent_dim]f32,
        out_host: *[d_model]f32,
    ) cuda.Error!void {
        const w_cpu = self.gpu_cpu.?;
        const st = self.stream;
        try cuda.memory.copyHtoDAsync(wl.mog_lat_in, std.mem.sliceAsBytes(latent), st);
        try launchMatmulBf16(
            self.fn_matmul_bf16,
            wl.mog_lat_in,
            w_cpu + self.cpu_refs.mog_input_proj_w,
            w_cpu + self.cpu_refs.mog_input_proj_b,
            wl.mog_lat_out,
            1,
            d_model,
            mog_latent_dim,
            1,
            0,
            st,
        );
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(out_host), wl.mog_lat_out, st);
        if (st) |s| try s.synchronize();
    }
};

fn restorePrefixKv(wl: WorkLayout, pk: DevicePtr, pv: DevicePtr, prefix_len: u32, stream: ?cuda.Stream) cuda.Error!void {
    const slice_bytes: u64 = @as(u64, prefix_len) * 256 * @sizeOf(f32);
    const dst_layer_stride: u64 = 2 * @as(u64, max_audio_seq) * 256 * @sizeOf(f32);
    const dst_batch_stride: u64 = @as(u64, max_audio_seq) * 256 * @sizeOf(f32);
    for (0..12) |li| {
        for (0..2) |b| {
            const dst_off = @as(u64, li) * dst_layer_stride + @as(u64, b) * dst_batch_stride;
            const src_off = (@as(u64, li) * 2 + @as(u64, b)) * slice_bytes;
            try cuda.memory.copyDtoDAsync(wl.temp_k_cache + dst_off, pk + src_off, slice_bytes, stream);
            try cuda.memory.copyDtoDAsync(wl.temp_v_cache + dst_off, pv + src_off, slice_bytes, stream);
        }
    }
}

// ============================================================================
// Sampling, Prompt Token Indexing, and BF16 Lookup Helpers
// ============================================================================

const SemanticSample = struct {
    c0: u32,
    pred_shift: u32,
};

/// Sliding-window (`2.0 s` = 25 frames) duration-state guidance matching VoXtream3's
/// `speaking_rate.json` and `voxtream/utils/generator/runtime.py`.
const SpeakingRateState = struct {
    const window_frames: usize = 25;
    const TableEntry = struct {
        rate: f32,
        target: [num_phone_states]f32,
        weight: f32,
        cfg_gamma: f32,
    };
    const table = [_]TableEntry{
        .{ .rate = 2.0, .target = .{ 52, 15, 1, 2, 1, 3 }, .weight = 2.0, .cfg_gamma = 1.25 },
        .{ .rate = 3.0, .target = .{ 29, 24, 2, 3, 1, 1 }, .weight = 2.0, .cfg_gamma = 1.50 },
        .{ .rate = 4.0, .target = .{ 40, 59, 5, 12, 1, 2 }, .weight = 2.0, .cfg_gamma = 2.00 },
        .{ .rate = 5.0, .target = .{ 27, 69, 6, 30, 2, 7 }, .weight = 2.0, .cfg_gamma = 2.50 },
        .{ .rate = 6.0, .target = .{ 24, 83, 6, 41, 1, 15 }, .weight = 2.0, .cfg_gamma = 3.00 },
    };

    target_log_p: [num_phone_states]f32,
    weight: f32,
    cfg_gamma: f32,
    cur_cnt: [num_phone_states]u32 = .{ 1, 1, 1, 1, 1, 1 },
    history: [window_frames]u32 = @splat(0),
    hist_len: usize = 0,
    hist_head: usize = 0,

    fn init(raw_rate: f32) SpeakingRateState {
        const rate = std.math.clamp(raw_rate, table[0].rate, table[table.len - 1].rate);
        var lo: usize = 0;
        var hi: usize = table.len - 1;
        for (1..table.len) |idx| {
            if (table[idx].rate >= rate) {
                lo = idx - 1;
                hi = idx;
                break;
            }
        }
        const a = table[lo];
        const b = table[hi];
        const span = b.rate - a.rate;
        const alpha: f32 = if (span > 0.0) (rate - a.rate) / span else 0.0;

        var sum_a: f32 = 0.0;
        var sum_b: f32 = 0.0;
        for (0..num_phone_states) |s| {
            sum_a += a.target[s];
            sum_b += b.target[s];
        }
        const target_total = sum_a + alpha * (sum_b - sum_a);
        var target_cnt: [num_phone_states]f32 = undefined;
        var norm_sum: f32 = 0.0;
        for (0..num_phone_states) |s| {
            const p = (a.target[s] / sum_a) + alpha * ((b.target[s] / sum_b) - (a.target[s] / sum_a));
            target_cnt[s] = @max(1.0, @round(target_total * p));
            norm_sum += target_cnt[s];
        }
        var log_p: [num_phone_states]f32 = undefined;
        for (0..num_phone_states) |s| {
            log_p[s] = @log(target_cnt[s] / norm_sum);
        }
        return .{
            .target_log_p = log_p,
            .weight = a.weight + alpha * (b.weight - a.weight),
            .cfg_gamma = a.cfg_gamma + alpha * (b.cfg_gamma - a.cfg_gamma),
        };
    }

    fn applyBias(self: *const SpeakingRateState, state_lse: *[num_phone_states]f32) void {
        var cur_sum: f32 = 0.0;
        for (self.cur_cnt) |c| cur_sum += @floatFromInt(c);
        const inv_sum = 1.0 / @max(cur_sum, 1.0);
        for (0..num_phone_states) |s| {
            const cur_p = @max(@as(f32, @floatFromInt(self.cur_cnt[s])) * inv_sum, 1.0e-6);
            state_lse[s] += self.weight * (self.target_log_p[s] - @log(cur_p));
        }
    }

    fn record(self: *SpeakingRateState, pred_shift: u32) void {
        const s: usize = @min(pred_shift, num_phone_states - 1);
        self.cur_cnt[s] += 1;
        if (self.hist_len < window_frames) {
            self.history[self.hist_len] = @intCast(s);
            self.hist_len += 1;
        } else {
            const dropped = self.history[self.hist_head];
            if (self.cur_cnt[dropped] > 1) self.cur_cnt[dropped] -= 1;
            self.history[self.hist_head] = @intCast(s);
            self.hist_head = (self.hist_head + 1) % window_frames;
        }
    }
};

fn sampleSemanticToken(
    logits: *const [2 * sem_head_rows]f32,
    opts: SynthesizeOptions,
    rate_state: ?*const SpeakingRateState,
    rng: std.Random,
) SemanticSample {
    const cond = logits[0..sem_head_rows];
    const uncond = logits[sem_head_rows .. 2 * sem_head_rows];

    // Shift state logits = logsumexp over `audio_vocab_size` on `cond` (un-CFG'd, per `utils/model.py`).
    var state_lse: [num_phone_states]f32 = undefined;
    for (0..num_phone_states) |s| {
        const row = cond[s * audio_vocab_size ..][0..audio_vocab_size];
        var m: f32 = -1.0e30;
        for (row) |v| m = @max(m, v);
        var sum: f32 = 0.0;
        for (row) |v| sum += @exp(v - m);
        state_lse[s] = m + @log(sum);
    }
    if (rate_state) |rs| rs.applyBias(&state_lse);

    const pred_shift: u32 = blk: {
        if (opts.greedy) {
            var best: u32 = 0;
            for (1..num_phone_states) |s| {
                if (state_lse[s] > state_lse[best]) best = @intCast(s);
            }
            break :blk best;
        }
        // Softmax(state_lse / temperature) + top-p sampling
        const inv_t = 1.0 / @max(opts.temperature, 1.0e-4);
        var m: f32 = -1.0e30;
        for (state_lse) |v| m = @max(m, v * inv_t);
        var probs: [num_phone_states]f32 = undefined;
        var sum: f32 = 0.0;
        for (0..num_phone_states) |s| {
            probs[s] = @exp(state_lse[s] * inv_t - m);
            sum += probs[s];
        }
        for (&probs) |*p| p.* /= sum;
        break :blk sampleTopP(&probs, opts.top_p, rng);
    };

    // Semantic token from CFG'd logits of selected `pred_shift`.
    const cfg_gamma: f32 = if (rate_state) |rs| rs.cfg_gamma else opts.cfg_gamma;
    const base = @as(usize, pred_shift) * audio_vocab_size;
    var cfg_row: [audio_vocab_size]f32 = undefined;
    for (0..audio_vocab_size) |k| {
        cfg_row[k] = cond[base + k] * cfg_gamma + (1.0 - cfg_gamma) * uncond[base + k];
    }

    const c0: u32 = blk: {
        if (opts.greedy) {
            var best: u32 = 0;
            for (1..audio_vocab_size) |k| {
                if (cfg_row[k] > cfg_row[best]) best = @intCast(k);
            }
            break :blk best;
        }
        const inv_t = 1.0 / @max(opts.temperature, 1.0e-4);
        var m: f32 = -1.0e30;
        for (cfg_row) |v| m = @max(m, v * inv_t);
        var probs: [audio_vocab_size]f32 = undefined;
        var sum: f32 = 0.0;
        for (0..audio_vocab_size) |k| {
            probs[k] = @exp(cfg_row[k] * inv_t - m);
            sum += probs[k];
        }
        for (&probs) |*p| p.* /= sum;
        break :blk sampleTopK(&probs, opts.top_k, rng);
    };

    return .{ .c0 = c0, .pred_shift = pred_shift };
}

fn sampleTopP(probs: []const f32, top_p: f32, rng: std.Random) u32 {
    const Entry = struct { idx: u32, p: f32 };
    var entries: [num_phone_states]Entry = undefined;
    for (probs, 0..) |p, i| entries[i] = .{ .idx = @intCast(i), .p = p };
    std.mem.sort(Entry, &entries, {}, struct {
        fn gt(_: void, a: Entry, b: Entry) bool {
            return a.p > b.p;
        }
    }.gt);

    var cum: f32 = 0.0;
    var kept: usize = 0;
    for (entries) |e| {
        cum += e.p;
        kept += 1;
        if (cum >= top_p) break;
    }
    var r = rng.float(f32) * cum;
    for (entries[0..kept]) |e| {
        if (r <= e.p) return e.idx;
        r -= e.p;
    }
    return entries[0].idx;
}

fn sampleTopK(probs: []const f32, top_k: u32, rng: std.Random) u32 {
    const k_cap: usize = @min(@as(usize, @max(top_k, 1)), 64);
    const Entry = struct { idx: u32, p: f32 };
    var top: [64]Entry = undefined;
    var n: usize = 0;

    for (probs, 0..) |p, idx| {
        if (n < k_cap) {
            top[n] = .{ .idx = @intCast(idx), .p = p };
            n += 1;
        } else {
            var min_i: usize = 0;
            for (1..k_cap) |j| {
                if (top[j].p < top[min_i].p) min_i = j;
            }
            if (p > top[min_i].p) {
                top[min_i] = .{ .idx = @intCast(idx), .p = p };
            }
        }
    }
    var sum: f32 = 0.0;
    for (top[0..n]) |e| sum += e.p;
    var r = rng.float(f32) * sum;
    for (top[0..n]) |e| {
        if (r <= e.p) return e.idx;
        r -= e.p;
    }
    return top[0].idx;
}

fn delayedPromptToken(prompt: *const phonemizer.VoicePrompt, batch: usize, cb: usize, t: usize) u16 {
    const raw_tok: u16 = blk: {
        if (cb == 0) {
            if (t == 0) break :blk audio_pad_token;
            break :blk prompt.audio_tokens[t - 1];
        }
        if (t < audio_delay_frames + 1) break :blk audio_pad_token;
        break :blk prompt.audio_tokens[cb * prompt.num_frames + (t - audio_delay_frames - 1)];
    };
    if (batch == 1 and raw_tok != audio_pad_token) return audio_unk_token;
    return raw_tok;
}

fn frameHasSpeech(pcm: []const f32) bool {
    var sum_sq: f64 = 0.0;
    for (pcm) |s| sum_sq += @as(f64, s) * @as(f64, s);
    const power = sum_sq / @as(f64, @floatFromInt(pcm.len));
    return 10.0 * std.math.log10(power + 1.0e-12) > -50.0;
}

fn addBf16Row(dst: []f32, blob: []const u8, table_off: u64, row_idx: u32, cols: u32) void {
    const start: usize = @intCast(table_off + @as(u64, row_idx) * @as(u64, cols) * 2);
    for (0..cols) |c| {
        const bits: u16 = std.mem.readInt(u16, blob[start + c * 2 ..][0..2], .little);
        const val: f32 = @bitCast(@as(u32, bits) << 16);
        dst[c] += val;
    }
}

fn computeMogCodebook0Norm(gpa: Allocator, io: std.Io, cpu_sf: *const SafetensorsFile) Error!f64 {
    const info = try cpu_sf.get("mog_codebooks");
    const cb0_bytes: usize = mimi_vocab_size * mog_latent_dim * 2;
    if (info.dtype != .bf16 or info.byte_len < cb0_bytes) return error.InvalidConfig;
    const raw = try gpa.alloc(u8, cb0_bytes);
    defer gpa.free(raw);
    const file = std.Io.Dir.cwd().openFile(io, cpu_sf.path, .{ .mode = .read_only }) catch return error.ReadFailed;
    defer file.close(io);
    const n = file.readPositionalAll(io, raw, cpu_sf.data_offset + info.offset) catch return error.ReadFailed;
    if (n != cb0_bytes) return error.ReadFailed;
    var norm_sq: f64 = 0.0;
    for (0..mimi_vocab_size * mog_latent_dim) |i| {
        const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        norm_sq += @as(f64, v) * @as(f64, v);
    }
    return @sqrt(norm_sq);
}

fn uploadPinned(hb: cuda.memory.HostBuffer, stream: ?cuda.Stream) cuda.Error!DevicePtr {
    const dev = try cuda.memory.alloc(hb.len);
    errdefer cuda.memory.free(dev) catch |err| std.log.warn("voxtream3 uploadPinned errdefer free failed: {t}", .{err});
    try cuda.memory.copyHtoDAsync(dev, hb, stream);
    return dev;
}

// ============================================================================
// Checkpoint Tensor Offset Resolution
// ============================================================================

fn fmtBuf(buf: *[128]u8, comptime fmt: []const u8, args: anytype) Error![]const u8 {
    return std.mem.print(buf, fmt, args) catch return error.InvalidConfig;
}

fn allocSfRaw(cursor: *u64, sf: *const SafetensorsFile, name: []const u8) Error!u64 {
    const info = try sf.get(name);
    const off = align256(cursor.*);
    cursor.* = off + info.byte_len;
    return off;
}

fn allocSfQ80(cursor: *u64, sf: *const SafetensorsFile, name: []const u8) Error!u64 {
    const info = try sf.get(name);
    if (info.ndim != 2 or (info.shape[1] % 32) != 0) return error.InvalidConfig;
    const n_cols = info.shape[0];
    const k_dim = info.shape[1];
    const row_bytes = k_dim + (k_dim / 32) * 2;
    const off = align256(cursor.*);
    cursor.* = off + n_cols * row_bytes;
    return off;
}

fn resolveCpuHostRefs(sf: *const SafetensorsFile) Error!CpuHostRefs {
    var cur: u64 = 0;
    const r: CpuHostRefs = .{
        .phone_emb = try allocSfRaw(&cur, sf, "phone_embeddings.weight"),
        .phone_attr_emb = try allocSfRaw(&cur, sf, "phone_attr_embeddings.weight"),
        .lang_emb = try allocSfRaw(&cur, sf, "lang_embeddings.weight"),
        .audio_emb = try allocSfRaw(&cur, sf, "audio_embeddings.weight"),
        .mog_codebooks = try allocSfRaw(&cur, sf, "mog_codebooks"),
        .mog_input_special = try allocSfRaw(&cur, sf, "mog_input_special.weight"),
        .total_bytes = align256(cur),
    };
    return r;
}

fn resolveCpuRefs(sf: *const SafetensorsFile) Error!CpuWeightsRef {
    var cur: u64 = 0;
    var r: CpuWeightsRef = undefined;
    var nbuf: [128]u8 = undefined;
    for (0..6) |li| {
        r.phone_layers[li] = .{
            .attn_norm = try allocSfRaw(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.sa_norm.scale", .{li})),
            .attn_q = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.q_proj.weight", .{li})),
            .attn_k = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.k_proj.weight", .{li})),
            .attn_v = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.v_proj.weight", .{li})),
            .attn_o = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.output_proj.weight", .{li})),
            .ffn_norm = try allocSfRaw(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp_norm.scale", .{li})),
            .ffn_gate = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w1.weight", .{li})),
            .ffn_down = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w2.weight", .{li})),
            .ffn_up = try allocSfQ80(&cur, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w3.weight", .{li})),
        };
    }
    r.phone_norm = try allocSfRaw(&cur, sf, "phone_former.norm.scale");
    r.spk_emb_proj = try allocSfRaw(&cur, sf, "spk_emb_proj.weight");
    r.mog_ar_head = try allocSfRaw(&cur, sf, "mog_ar_head");
    r.mog_input_proj_w = try allocSfRaw(&cur, sf, "mog_input_proj.weight");
    r.mog_input_proj_b = try allocSfRaw(&cur, sf, "mog_input_proj.bias");
    r.mog_prefix_proj = try allocSfRaw(&cur, sf, "mog_prefix_proj.weight");
    r.mog_temp_proj = try allocSfRaw(&cur, sf, "mog_temp_proj.weight");
    r.mog_step_emb = try allocSfRaw(&cur, sf, "mog_step_embedding");
    r.mog_proj_logits = try allocSfRaw(&cur, sf, "mog_head.proj_logits.weight");
    r.mog_proj_mu_res = try allocSfRaw(&cur, sf, "mog_head.proj_mu_res.weight");
    r.mog_proj_log_std = try allocSfRaw(&cur, sf, "mog_head.proj_log_std.weight");
    r.mog_proj_mus_q8 = try allocSfRaw(&cur, sf, "mog_head.proj_mus_q8");
    r.mog_proj_mus_scale = try allocSfRaw(&cur, sf, "mog_head.proj_mus_q8_scale");
    r.mog_low_mat_q8 = try allocSfRaw(&cur, sf, "mog_head.low_mat_q8");
    r.mog_low_mat_scale = try allocSfRaw(&cur, sf, "mog_head.low_mat_q8_scale");
    r.total_bytes = align256(cur);
    return r;
}

fn copySfRaw(raw: []const u8, sf: *const SafetensorsFile, name: []const u8, dst: []u8, dst_off: u64) Error!void {
    const info = try sf.get(name);
    const src = raw[@intCast(info.offset)..][0..@intCast(info.byte_len)];
    const off: usize = @intCast(dst_off);
    @memcpy(dst[off .. off + src.len], src);
}

fn packSfBf16ToQ80(raw: []const u8, sf: *const SafetensorsFile, name: []const u8, dst: []u8, dst_off: u64) Error!void {
    const info = try sf.get(name);
    if (info.dtype != .bf16 or info.ndim != 2 or (info.shape[1] % 32) != 0) return error.InvalidConfig;
    const n_cols: usize = @intCast(info.shape[0]);
    const k_dim: usize = @intCast(info.shape[1]);
    const n_blocks: usize = k_dim / 32;
    const dst_row_bytes: usize = k_dim + n_blocks * 2;
    const src = raw[@intCast(info.offset)..][0..@intCast(info.byte_len)];
    const base: usize = @intCast(dst_off);

    for (0..n_cols) |r| {
        const srow = src[r * k_dim * 2 ..][0 .. k_dim * 2];
        const drow = dst[base + r * dst_row_bytes ..][0..dst_row_bytes];
        for (0..n_blocks) |blk| {
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..32) |j| {
                const bits = std.mem.readInt(u16, srow[(blk * 32 + j) * 2 ..][0..2], .little);
                const fv: f32 = @bitCast(@as(u32, bits) << 16);
                vals[j] = fv;
                amax = @max(amax, @abs(fv));
            }
            const scale_f16: f16 = @floatCast(amax / 127.0);
            const eff_scale: f32 = @floatCast(scale_f16);
            const inv: f32 = if (eff_scale > 0.0) 1.0 / eff_scale else 0.0;
            for (0..32) |j| {
                const clamped: i32 = @intFromFloat(std.math.clamp(@round(vals[j] * inv), -127.0, 127.0));
                drow[blk * 32 + j] = @bitCast(@as(i8, @intCast(clamped)));
            }
            std.mem.writeInt(u16, drow[k_dim + blk * 2 ..][0..2], @bitCast(scale_f16), .little);
        }
    }
}

fn packCpuHostTables(raw: []const u8, sf: *const SafetensorsFile, refs: *const CpuHostRefs, dst: []u8) Error!void {
    try copySfRaw(raw, sf, "phone_embeddings.weight", dst, refs.phone_emb);
    try copySfRaw(raw, sf, "phone_attr_embeddings.weight", dst, refs.phone_attr_emb);
    try copySfRaw(raw, sf, "lang_embeddings.weight", dst, refs.lang_emb);
    try copySfRaw(raw, sf, "audio_embeddings.weight", dst, refs.audio_emb);
    try copySfRaw(raw, sf, "mog_codebooks", dst, refs.mog_codebooks);
    try copySfRaw(raw, sf, "mog_input_special.weight", dst, refs.mog_input_special);
}

fn packCpuGpuWeights(raw: []const u8, sf: *const SafetensorsFile, refs: *const CpuWeightsRef, dst: []u8) Error!void {
    var nbuf: [128]u8 = undefined;
    for (0..6) |li| {
        const lr = refs.phone_layers[li];
        try copySfRaw(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.sa_norm.scale", .{li}), dst, lr.attn_norm);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.q_proj.weight", .{li}), dst, lr.attn_q);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.k_proj.weight", .{li}), dst, lr.attn_k);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.v_proj.weight", .{li}), dst, lr.attn_v);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.attn.output_proj.weight", .{li}), dst, lr.attn_o);
        try copySfRaw(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp_norm.scale", .{li}), dst, lr.ffn_norm);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w1.weight", .{li}), dst, lr.ffn_gate);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w2.weight", .{li}), dst, lr.ffn_down);
        try packSfBf16ToQ80(raw, sf, try fmtBuf(&nbuf, "phone_former.layers.{d}.mlp.w3.weight", .{li}), dst, lr.ffn_up);
    }
    try copySfRaw(raw, sf, "phone_former.norm.scale", dst, refs.phone_norm);
    try copySfRaw(raw, sf, "spk_emb_proj.weight", dst, refs.spk_emb_proj);
    try copySfRaw(raw, sf, "mog_ar_head", dst, refs.mog_ar_head);
    try copySfRaw(raw, sf, "mog_input_proj.weight", dst, refs.mog_input_proj_w);
    try copySfRaw(raw, sf, "mog_input_proj.bias", dst, refs.mog_input_proj_b);
    try copySfRaw(raw, sf, "mog_prefix_proj.weight", dst, refs.mog_prefix_proj);
    try copySfRaw(raw, sf, "mog_temp_proj.weight", dst, refs.mog_temp_proj);
    try copySfRaw(raw, sf, "mog_step_embedding", dst, refs.mog_step_emb);
    try copySfRaw(raw, sf, "mog_head.proj_logits.weight", dst, refs.mog_proj_logits);
    try copySfRaw(raw, sf, "mog_head.proj_mu_res.weight", dst, refs.mog_proj_mu_res);
    try copySfRaw(raw, sf, "mog_head.proj_log_std.weight", dst, refs.mog_proj_log_std);
    try copySfRaw(raw, sf, "mog_head.proj_mus_q8", dst, refs.mog_proj_mus_q8);
    try copySfRaw(raw, sf, "mog_head.proj_mus_q8_scale", dst, refs.mog_proj_mus_scale);
    try copySfRaw(raw, sf, "mog_head.low_mat_q8", dst, refs.mog_low_mat_q8);
    try copySfRaw(raw, sf, "mog_head.low_mat_q8_scale", dst, refs.mog_low_mat_scale);
}

fn align256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

fn allocPackedTensor(cursor: *u64, stack: *const gguf_mod.StackInfo, name: []const u8, as_q4_0: bool) Error!u64 {
    const t = try stack.getTensor(name);
    const off = align256(cursor.*);
    const bytes: u64 = if (as_q4_0) blk: {
        const k_dim = t.ne[0];
        const n_cols = t.ne[1];
        if ((k_dim % 32) != 0) return error.InvalidConfig;
        break :blk n_cols * (k_dim / 2 + (k_dim / 32) * 2);
    } else t.byte_len;
    cursor.* = off + bytes;
    return off;
}

fn resolveLlamaStack(
    comptime n: usize,
    cursor: *u64,
    stack: *const gguf_mod.StackInfo,
    linear_q4_0: bool,
) Error![n]LlamaLayerRef {
    var layers: [n]LlamaLayerRef = undefined;
    var nbuf: [128]u8 = undefined;
    for (0..n) |li| {
        layers[li] = .{
            .attn_norm = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_norm.weight", .{li}), false),
            .attn_q = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_q.weight", .{li}), linear_q4_0),
            .attn_k = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_k.weight", .{li}), linear_q4_0),
            .attn_v = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_v.weight", .{li}), linear_q4_0),
            .attn_o = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.attn_output.weight", .{li}), linear_q4_0),
            .ffn_norm = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_norm.weight", .{li}), false),
            .ffn_gate = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_gate.weight", .{li}), linear_q4_0),
            .ffn_up = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_up.weight", .{li}), linear_q4_0),
            .ffn_down = try allocPackedTensor(cursor, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_down.weight", .{li}), linear_q4_0),
        };
    }
    return layers;
}

fn resolveTempRefs(stack: *const gguf_mod.StackInfo) Error!TempRefs {
    var cur: u64 = 0;
    const layers = try resolveLlamaStack(12, &cur, stack, temp_former_q4_0);
    const output_norm = try allocPackedTensor(&cur, stack, "output_norm.weight", false);
    const rope_freqs = try allocPackedTensor(&cur, stack, "rope_freqs.weight", false);
    // Keep `sem_head` (`output.weight`) strictly in Q8_0 (never 4-bit!).
    const sem_head = try allocPackedTensor(&cur, stack, "output.weight", false);
    return .{
        .layers = layers,
        .output_norm = output_norm,
        .rope_freqs = rope_freqs,
        .sem_head = sem_head,
        .total_bytes = align256(cur),
    };
}

fn resolveDepRefs(stack: *const gguf_mod.StackInfo) Error!DepRefs {
    var cur: u64 = 0;
    const layers = try resolveLlamaStack(2, &cur, stack, false);
    const output_norm = try allocPackedTensor(&cur, stack, "output_norm.weight", false);
    const rope_freqs = try allocPackedTensor(&cur, stack, "rope_freqs.weight", false);
    return .{
        .layers = layers,
        .output_norm = output_norm,
        .rope_freqs = rope_freqs,
        .total_bytes = align256(cur),
    };
}

fn resolveMogRefs(stack: *const gguf_mod.StackInfo) Error!MogRefs {
    var cur: u64 = 0;
    var layers: [3]MogLayerRef = undefined;
    var nbuf: [128]u8 = undefined;
    for (0..3) |li| {
        layers[li] = .{
            .ffn_norm = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_norm.weight", .{li}), false),
            .ffn_gate = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_gate.weight", .{li}), false),
            .ffn_up = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_up.weight", .{li}), false),
            .ffn_down = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_down.weight", .{li}), false),
            .post_ffw_norm = try allocPackedTensor(&cur, stack, try fmtBuf(&nbuf, "blk.{d}.post_ffw_norm.weight", .{li}), false),
        };
    }
    const output_norm = try allocPackedTensor(&cur, stack, "output_norm.weight", false);
    return .{
        .layers = layers,
        .output_norm = output_norm,
        .total_bytes = align256(cur),
    };
}

/// Copies a raw GGUF tensor verbatim (norms, rope_freqs) or repacks a `Q8_0` matrix
/// into aligned split-row `Q8_0` (or `Q4_0` when `as_q4_0 == true`).
fn packGgufTensor(
    raw: []const u8,
    stack: *const gguf_mod.StackInfo,
    name: []const u8,
    dst: []u8,
    dst_off: u64,
    as_q4_0: bool,
) Error!void {
    const t = try stack.getTensor(name);
    const src = raw[@intCast(t.offset)..][0..@intCast(t.byte_len)];
    const off: usize = @intCast(dst_off);
    if (t.format != .q8_0) {
        @memcpy(dst[off .. off + src.len], src);
        return;
    }

    const k_dim: usize = @intCast(t.ne[0]);
    const n_cols: usize = @intCast(t.ne[1]);
    const n_blocks: usize = k_dim / 32;
    const src_row_bytes: usize = n_blocks * 34;

    if (!as_q4_0) {
        const dst_row_bytes: usize = k_dim + n_blocks * 2;
        for (0..n_cols) |r| {
            const srow = src[r * src_row_bytes ..][0..src_row_bytes];
            const drow = dst[off + r * dst_row_bytes ..][0..dst_row_bytes];
            for (0..n_blocks) |blk| {
                const sb = srow[blk * 34 ..][0..34];
                @memcpy(drow[blk * 32 ..][0..32], sb[2..34]);
                @memcpy(drow[k_dim + blk * 2 ..][0..2], sb[0..2]);
            }
        }
        return;
    }

    // Re-quantize GGML Q8_0 blocks -> aligned split-row Q4_0 (`u[j] = s[j] + 8 in 0..15`).
    const q_bytes: usize = k_dim / 2;
    const dst_row_bytes: usize = q_bytes + n_blocks * 2;
    for (0..n_cols) |r| {
        const srow = src[r * src_row_bytes ..][0..src_row_bytes];
        const drow = dst[off + r * dst_row_bytes ..][0..dst_row_bytes];
        for (0..n_blocks) |blk| {
            const sb = srow[blk * 34 ..][0..34];
            const d8: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, sb[0..2], .little))));
            var vals: [32]f32 = undefined;
            var max_abs: f32 = 0.0;
            var v_max: f32 = 0.0;
            for (0..32) |j| {
                const q8: i8 = @bitCast(sb[2 + j]);
                const fv = @as(f32, @floatFromInt(q8)) * d8;
                vals[j] = fv;
                const av = @abs(fv);
                if (av > max_abs) {
                    max_abs = av;
                    v_max = fv;
                }
            }
            const d4_f16: f16 = @floatCast(v_max / -8.0);
            const d4_eff: f32 = @floatCast(d4_f16);
            const inv: f32 = if (d4_eff != 0.0) 1.0 / d4_eff else 0.0;
            var u: [32]u8 = undefined;
            for (0..32) |j| {
                const s_i32: i32 = @intFromFloat(std.math.clamp(@round(vals[j] * inv), -8.0, 7.0));
                u[j] = @intCast(s_i32 + 8);
            }
            // Pack each 16-elem half into 8 bytes matching `ttsMatmulQ40Dp4a`:
            // bytes 0..3 = u[0..3] | (u[4..7] << 4), bytes 4..7 = u[8..11] | (u[12..15] << 4).
            const db = drow[blk * 16 ..][0..16];
            for (0..4) |b| {
                db[b] = u[b] | (u[b + 4] << 4);
                db[4 + b] = u[8 + b] | (u[12 + b] << 4);
                db[8 + b] = u[16 + b] | (u[20 + b] << 4);
                db[12 + b] = u[24 + b] | (u[28 + b] << 4);
            }
            const d4_bits: u16 = @bitCast(d4_f16);
            std.mem.writeInt(u16, drow[q_bytes + blk * 2 ..][0..2], d4_bits, .little);
        }
    }
}

fn packTempStack(gpa: Allocator, io: std.Io, stack: *const gguf_mod.StackInfo, refs: *const TempRefs, dst: []u8) Error!void {
    const raw = try gpa.alloc(u8, @intCast(stack.weights_bytes));
    defer gpa.free(raw);
    try stack.readPayload(io, raw);

    var nbuf: [128]u8 = undefined;
    for (0..12) |li| {
        const lr = refs.layers[li];
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_norm.weight", .{li}), dst, lr.attn_norm, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_q.weight", .{li}), dst, lr.attn_q, temp_former_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_k.weight", .{li}), dst, lr.attn_k, temp_former_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_v.weight", .{li}), dst, lr.attn_v, temp_former_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_output.weight", .{li}), dst, lr.attn_o, temp_former_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_norm.weight", .{li}), dst, lr.ffn_norm, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_gate.weight", .{li}), dst, lr.ffn_gate, temp_former_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_up.weight", .{li}), dst, lr.ffn_up, temp_former_q4_0);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_down.weight", .{li}), dst, lr.ffn_down, temp_former_q4_0);
    }
    try packGgufTensor(raw, stack, "output_norm.weight", dst, refs.output_norm, false);
    try packGgufTensor(raw, stack, "rope_freqs.weight", dst, refs.rope_freqs, false);
    try packGgufTensor(raw, stack, "output.weight", dst, refs.sem_head, false);
}

fn packDepStack(gpa: Allocator, io: std.Io, stack: *const gguf_mod.StackInfo, refs: *const DepRefs, dst: []u8) Error!void {
    const raw = try gpa.alloc(u8, @intCast(stack.weights_bytes));
    defer gpa.free(raw);
    try stack.readPayload(io, raw);

    var nbuf: [128]u8 = undefined;
    for (0..2) |li| {
        const lr = refs.layers[li];
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_norm.weight", .{li}), dst, lr.attn_norm, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_q.weight", .{li}), dst, lr.attn_q, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_k.weight", .{li}), dst, lr.attn_k, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_v.weight", .{li}), dst, lr.attn_v, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.attn_output.weight", .{li}), dst, lr.attn_o, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_norm.weight", .{li}), dst, lr.ffn_norm, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_gate.weight", .{li}), dst, lr.ffn_gate, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_up.weight", .{li}), dst, lr.ffn_up, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_down.weight", .{li}), dst, lr.ffn_down, false);
    }
    try packGgufTensor(raw, stack, "output_norm.weight", dst, refs.output_norm, false);
    try packGgufTensor(raw, stack, "rope_freqs.weight", dst, refs.rope_freqs, false);
}

fn packMogStack(gpa: Allocator, io: std.Io, stack: *const gguf_mod.StackInfo, refs: *const MogRefs, dst: []u8) Error!void {
    const raw = try gpa.alloc(u8, @intCast(stack.weights_bytes));
    defer gpa.free(raw);
    try stack.readPayload(io, raw);

    var nbuf: [128]u8 = undefined;
    for (0..3) |li| {
        const ml = refs.layers[li];
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_norm.weight", .{li}), dst, ml.ffn_norm, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_gate.weight", .{li}), dst, ml.ffn_gate, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_up.weight", .{li}), dst, ml.ffn_up, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.ffn_down.weight", .{li}), dst, ml.ffn_down, false);
        try packGgufTensor(raw, stack, try fmtBuf(&nbuf, "blk.{d}.post_ffw_norm.weight", .{li}), dst, ml.post_ffw_norm, false);
    }
    try packGgufTensor(raw, stack, "output_norm.weight", dst, refs.output_norm, false);
}

// ============================================================================
// CUDA Kernel Launch Wrappers
// ============================================================================

fn launchRmsNorm(
    func: cuda.Function,
    inp: DevicePtr,
    w: DevicePtr,
    out: DevicePtr,
    rows: u32,
    dim: u32,
    eps: f32,
    unit_offset: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    var a_i = inp;
    var a_w = w;
    var a_o = out;
    var a_d = dim;
    var a_e = eps;
    var a_u = unit_offset;
    var params = [_]?*anyopaque{ &a_i, &a_w, &a_o, &a_d, &a_e, &a_u };
    try cuda.launchRaw(func, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

fn launchRope(
    func: cuda.Function,
    buf: DevicePtr,
    rope_freqs: DevicePtr,
    batch_size: u32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    pos_start: u32,
    rope_theta: f32,
    use_freqs: u32,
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
    var a_uf = use_freqs;
    var a_pp = pos_ptr;
    var a_pf = pos_flags;
    var params = [_]?*anyopaque{ &a_b, &a_rf, &a_sl, &a_nh, &a_hd, &a_ps, &a_th, &a_uf, &a_pp, &a_pf };
    try cuda.launchRaw(func, .{ .grid = .{ .x = n_heads, .y = batch_size * seq_len }, .block = .{ .x = 64 }, .stream = stream }, &params);
}

fn launchCopyToKv(
    func: cuda.Function,
    src: DevicePtr,
    cache: DevicePtr,
    batch_size: u32,
    seq_len: u32,
    kv_dim: u32,
    max_seq: u32,
    pos_start: u32,
    pos_ptr: DevicePtr,
    use_dev_pos: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const total = batch_size * seq_len * kv_dim;
    const grid = (total + 255) / 256;
    var a_s = src;
    var a_c = cache;
    var a_b = batch_size;
    var a_sl = seq_len;
    var a_kd = kv_dim;
    var a_ms = max_seq;
    var a_ps = pos_start;
    var a_pp = pos_ptr;
    var a_dp = use_dev_pos;
    var params = [_]?*anyopaque{ &a_s, &a_c, &a_b, &a_sl, &a_kd, &a_ms, &a_ps, &a_pp, &a_dp };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

fn launchGqa(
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

fn launchMatmulQ80(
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

fn launchMatmulBf16(
    func: cuda.Function,
    x: DevicePtr,
    w: DevicePtr,
    bias: DevicePtr,
    y: DevicePtr,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
    trans: u32,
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
    var a_tr = trans;
    var params = [_]?*anyopaque{ &a_x, &a_w, &a_b, &a_y, &a_m, &a_n, &a_k, &a_hb, &a_tr };
    try cuda.launchRaw(func, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

fn launchMatmulSplitQ8(
    func: cuda.Function,
    x: DevicePtr,
    vals: DevicePtr,
    scales: DevicePtr,
    y: DevicePtr,
    n_cols: u32,
    k_dim: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const gx = (n_cols + 3) / 4;
    var a_x = x;
    var a_v = vals;
    var a_s = scales;
    var a_y = y;
    var a_n = n_cols;
    var a_k = k_dim;
    var params = [_]?*anyopaque{ &a_x, &a_v, &a_s, &a_y, &a_n, &a_k };
    try cuda.launchRaw(func, .{ .grid = .{ .x = gx }, .block = .{ .x = 128 }, .stream = stream }, &params);
}

fn launchGatedAct(
    func: cuda.Function,
    gate: DevicePtr,
    up: DevicePtr,
    out: DevicePtr,
    n_elems: u32,
    use_gelu: u32,
    stream: ?cuda.Stream,
) cuda.Error!void {
    const grid = (n_elems + 255) / 256;
    var a_g = gate;
    var a_u = up;
    var a_o = out;
    var a_n = n_elems;
    var a_ug = use_gelu;
    var params = [_]?*anyopaque{ &a_g, &a_u, &a_o, &a_n, &a_ug };
    try cuda.launchRaw(func, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 }, .stream = stream }, &params);
}

test "SpeakingRateState interpolates VoXtream3 speaking_rate table and biases shift states" {
    const slow = SpeakingRateState.init(2.0);
    const mid = SpeakingRateState.init(4.0);
    const fast = SpeakingRateState.init(6.0);
    const interp = SpeakingRateState.init(4.5);

    try std.testing.expectApproxEqAbs(@as(f32, 1.25), slow.cfg_gamma, 1.0e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.00), mid.cfg_gamma, 1.0e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.00), fast.cfg_gamma, 1.0e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.25), interp.cfg_gamma, 1.0e-5);

    // Slow pace favors state 0 (hold) over state 5 (jump+2); fast pace shifts toward higher states.
    var lse_slow: [num_phone_states]f32 = @splat(0.0);
    var lse_fast: [num_phone_states]f32 = @splat(0.0);
    slow.applyBias(&lse_slow);
    fast.applyBias(&lse_fast);
    try std.testing.expect(lse_slow[0] > lse_fast[0]);
    try std.testing.expect(lse_fast[5] > lse_slow[5]);

    // Sliding window caps history to 25 frames and keeps counts >= 1.
    var st = SpeakingRateState.init(5.0);
    for (0..30) |_| st.record(3);
    try std.testing.expectEqual(@as(u32, 26), st.cur_cnt[3]);
    for (0..30) |_| st.record(0);
    try std.testing.expectEqual(@as(u32, 1), st.cur_cnt[3]);
}
