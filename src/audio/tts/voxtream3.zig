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
const log = std.log.scoped(.tts);
const cuda = @import("cuda");
const audio = @import("../root.zig");
const lexicon_mod = @import("lexicon.zig");
const phonemizer = @import("phonemizer.zig");
const safetensors = @import("safetensors.zig");
const gguf_mod = @import("voxtream3_gguf.zig");
const mimi_mod = @import("mimi.zig");
const ops = @import("voxtream3_ops.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = safetensors.SafetensorsFile;

/// Hard card-wide VRAM ceiling (22 GiB) matching `AGENTS.md` machine safety.
pub const default_vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes;
/// VoXtream3 / Mimi native output sample rate (24 kHz).
pub const output_sample_rate: u32 = 24000;
/// Hidden dimension across `phone_former`, `temp_former`, `dep_former`, and `mog_head`.
pub const d_model: u32 = ops.d_model;
/// Intermediate FFN dimension across all VoXtream3 stacks.
pub const ffn_dim: u32 = ops.ffn_dim;
/// Audio vocabulary size per embedded codebook (`2048` Mimi + `UNK(2048)` + `PAD(2049)`).
pub const audio_vocab_size: u32 = ops.audio_vocab_size;
/// Active Mimi RVQ codebook vocabulary size (`2048`).
pub const mimi_vocab_size: u32 = ops.mimi_vocab_size;
/// Special token ID representing masked/unconditional CFG audio frames.
pub const audio_unk_token: u16 = ops.audio_unk_token;
/// Special token ID representing delayed padding audio frames.
pub const audio_pad_token: u16 = ops.audio_pad_token;
/// Semantic head output dimension (`6` phone shift states × `2050` tokens).
pub const sem_head_rows: u32 = ops.sem_head_rows;
/// Number of phoneme pointer shift states predicted jointly with `c0`.
pub const num_phone_states: u32 = ops.num_phone_states;
/// Number of AR acoustic codebooks predicted by `dep_former` before the MoG head.
pub const mog_ar_levels: u32 = 3;
/// Number of embedded codebooks (`1` semantic + `3` AR acoustic; remaining `28` via MoG latent).
pub const num_embedded_codebooks: u32 = 4;
/// Total codebooks in Mimi prompts.
pub const num_codebooks: u32 = 32;
/// MoG continuous latent dimension (`256`).
pub const mog_latent_dim: u32 = ops.mog_latent_dim;
/// Number of isotropic Gaussian components in the VoXtream3 MoG head (`1024`).
pub const mog_num_components: u32 = ops.mog_num_components;
/// Low-rank basis rank of each MoG component (`64`).
pub const mog_low_rank: u32 = ops.mog_low_rank;
/// Maximum phoneme sequence length supported by GPU scratch buffers.
pub const max_phone_seq: u32 = ops.max_phone_seq;
/// Maximum audio frame sequence length supported by `temp_former` KV cache.
pub const max_audio_seq: u32 = ops.max_audio_seq;
/// Sliding attention window for `temp_former` (frames).
pub const audio_window_size: u32 = 625;
/// Sliding attention window for `phone_former` (phoneme rows).
pub const phone_window_size: u32 = 625;
/// Maximum look-ahead window for `phone_former` (`5` rows per layer).
pub const phone_look_ahead: u32 = 5;
/// Delay between semantic token `c0` and acoustic codebooks (`1` frame = 80 ms).
pub const audio_delay_frames: u32 = ops.audio_delay_frames;
/// Whether `temp_former` 12L linear weights are packed as `Q4_0` (false = `Q8_0` parity).
pub const temp_former_q4_0: bool = ops.temp_former_q4_0;

const phone_attr_offsets = [6]u32{ 0, 4, 6, 11, 13, 31 };

const CpuHostRefs = ops.CpuHostRefs;
const CpuWeightsRef = ops.CpuWeightsRef;
const TempRefs = ops.TempRefs;
const DepRefs = ops.DepRefs;
const MogRefs = ops.MogRefs;
const WorkLayout = ops.WorkLayout;
const SpeakingRateState = ops.SpeakingRateState;
const PhoneCursor = ops.PhoneCursor;

const restorePrefixKv = ops.restorePrefixKv;
const delayedPromptToken = ops.delayedPromptToken;
const frameHasSpeech = ops.frameHasSpeech;
const addBf16Row = ops.addBf16Row;
const computeMogCodebook0Norm = ops.computeMogCodebook0Norm;
const uploadPinned = ops.uploadPinned;
const resolveCpuHostRefs = ops.resolveCpuHostRefs;
const resolveCpuRefs = ops.resolveCpuRefs;
const packCpuHostTables = ops.packCpuHostTables;
const packCpuGpuWeights = ops.packCpuGpuWeights;
const resolveTempRefs = ops.resolveTempRefs;
const resolveDepRefs = ops.resolveDepRefs;
const resolveMogRefs = ops.resolveMogRefs;
const packTempStack = ops.packTempStack;
const packDepStack = ops.packDepStack;
const packMogStack = ops.packMogStack;
const launchRmsNorm = ops.launchRmsNorm;
const launchRope = ops.launchRope;
const launchCopyToKv = ops.launchCopyToKv;
const launchGqa = ops.launchGqa;
const launchAddScale = ops.launchAddScale;
const launchMatmulQ80 = ops.launchMatmulQ80;
const launchMatmulBf16 = ops.launchMatmulBf16;
const launchMatmulSplitQ8 = ops.launchMatmulSplitQ8;
const launchGatedAct = ops.launchGatedAct;

/// Unified host-level VRAM residency callback (`cuda.transfer.ResourceHook`).
pub const ResidencyHook = cuda.transfer.ResourceHook;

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
    /// Optional user pronunciation lexicon override file (`#104`, defaults to built-in FR/tech table).
    lexicon_path: ?[]const u8 = null,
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
    /// Optional separate temperature for `pred_shift` duration sampling (`null` uses `temperature`).
    shift_temperature: ?f32 = null,
    top_p: f32 = 0.82,
    top_k: u32 = 50,
    cfg_gamma: f32 = 2.0,
    /// When true and `speaking_rate != null`, let `SpeakingRateState.cfg_gamma` drive semantic CFG.
    use_rate_cfg_gamma: bool = false,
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
    /// When true, EN code-switched words switch `lang_emb` per phoneme row (`#104`).
    code_switch_lang_emb: bool = false,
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
    lexicon: lexicon_mod.PronunciationLexicon,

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

    // Multi-style `(voice, lang)` prompt prefix LRU cache (`#105`, 6 slots ~32 MiB max VRAM;
    // receptive field of 6L look_ahead=5 is 30 rows, so `0..prompt_len-31` is 100% bit-exact).
    prefix_cache: [prefix_cache_slots]PrefixCacheSlot = @splat(.{}),
    prefix_lru_tick: u64 = 0,
    prefix_cache_hits: u64 = 0,
    prefix_cache_misses: u64 = 0,
    /// Reusable phoneme-alignment repeat counter cleared per synthesis call (`#77`).
    state_counter: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    const prefix_cache_slots: usize = 6;

    const PrefixCacheSlot = struct {
        voice_ptr: usize = 0,
        lang_id: u32 = std.math.maxInt(u32),
        prompt_len: u32 = 0,
        prefix_len: u32 = 0,
        last_use: u64 = 0,
        prompt_audio_host: ?[]f32 = null,
        spk_proj_host: [2 * d_model]f32 = @splat(0.0),
        gpu_prefix_k: ?DevicePtr = null,
        gpu_prefix_v: ?DevicePtr = null,
        gpu_phone_prefix_k: ?DevicePtr = null,
        gpu_phone_prefix_v: ?DevicePtr = null,

        fn freeBuffers(self: *PrefixCacheSlot, gpa: Allocator) void {
            inline for (.{ &self.gpu_phone_prefix_v, &self.gpu_phone_prefix_k, &self.gpu_prefix_v, &self.gpu_prefix_k }) |slot| {
                if (slot.*) |p| {
                    cuda.memory.free(p) catch |err| log.warn("voxtream3 prefix free failed: {t}", .{err});
                    slot.* = null;
                }
            }
            if (self.prompt_audio_host) |buf| {
                gpa.free(buf);
                self.prompt_audio_host = null;
            }
            self.voice_ptr = 0;
            self.lang_id = std.math.maxInt(u32);
            self.prompt_len = 0;
            self.prefix_len = 0;
            self.last_use = 0;
        }
    };

    const ResolvedVoice = struct {
        prompt: *const phonemizer.VoicePrompt,
        style: ?audio.VoiceStyle,
    };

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

        var lex = try lexicon_mod.PronunciationLexicon.initDefault(gpa);
        errdefer lex.deinit();
        if (cfg.lexicon_path) |lp| {
            _ = try lex.loadOverridesFile(io, lp);
        }

        var jit: cuda.Jit = .{};
        const module = try cuda.Module.loadPtx(kernel_image, &jit);
        errdefer module.unload() catch |err| log.warn("voxtream3 module unload failed on errdefer: {t}", .{err});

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
            .lexicon = lex,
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
        if (self.pinned_cpu) |h| cuda.memory.freeHost(h) catch |err| log.warn("voxtream3 freeHost cpu failed: {t}", .{err});
        if (self.pinned_temp) |h| cuda.memory.freeHost(h) catch |err| log.warn("voxtream3 freeHost temp failed: {t}", .{err});
        if (self.pinned_dep) |h| cuda.memory.freeHost(h) catch |err| log.warn("voxtream3 freeHost dep failed: {t}", .{err});
        if (self.pinned_mog) |h| cuda.memory.freeHost(h) catch |err| log.warn("voxtream3 freeHost mog failed: {t}", .{err});
        self.mimi.deinit();
        if (self.espeak) |*e| e.deinit();
        self.lexicon.deinit();
        var vit = self.voices.iterator();
        while (vit.next()) |entry| {
            self.gpa.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.gpa);
        }
        self.voices.deinit(self.gpa);
        self.state_counter.deinit(self.gpa);
        if (self.voices_dir) |d| self.gpa.free(d);
        self.gpa.free(self.default_voice);
        self.module.unload() catch |err| log.warn("voxtream3 module unload failed: {t}", .{err});
        if (self.stream) |s| s.destroy() catch |err| log.warn("voxtream3 stream destroy failed: {t}", .{err});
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
        if (self.cuda_ctx) |c| c.setCurrent() catch |err| log.warn("voxtream3 setCurrent on evict failed: {t}", .{err});
        if (self.stream) |s| s.synchronize() catch |err| log.warn("voxtream3 stream sync on evict failed: {t}", .{err});
        inline for (.{ &self.graph_temp_decode, &self.graph_mog_mlp, &self.graph_mog_proj }) |gslot| {
            if (gslot.*) |exec| {
                exec.destroy() catch |err| log.warn("voxtream3 destroy graph_exec failed: {t}", .{err});
                gslot.* = null;
            }
        }
        for (&self.graph_dep) |*gslot| {
            if (gslot.*) |exec| {
                exec.destroy() catch |err| log.warn("voxtream3 destroy dep graph_exec failed: {t}", .{err});
                gslot.* = null;
            }
        }
        self.mimi.evictFromGpu();
        for (&self.prefix_cache) |*slot| slot.freeBuffers(self.gpa);
        inline for (.{ &self.gpu_work, &self.gpu_mog, &self.gpu_dep, &self.gpu_temp, &self.gpu_cpu }) |slot| {
            if (slot.*) |p| {
                cuda.memory.free(p) catch |err| log.warn("voxtream3 gpu free failed: {t}", .{err});
                slot.* = null;
            }
        }
    }

    /// `VramArbiter` eviction callback (`evictFn`) matching `src/serve/vram_arbiter.zig`.
    /// Uses `tryLock()` to avoid AB-BA deadlock when a foreground synthesis owns `self.mu`.
    pub fn evictCallback(ctx: *anyopaque) void {
        const self: *Voxtream3Tts = @ptrCast(@alignCast(ctx));
        if (!self.mu.tryLock()) return;
        defer self.mu.unlock(self.io);
        self.evictFromGpu();
    }

    /// Non-reentrant async preload callback for `VramArbiter` `DmaWorker.copy_stream` (`#88` Lot 3.4).
    /// Uses `tryLock()` so speculative background DMA never deadlocks with foreground `acquireResource`.
    pub fn preloadCallback(ctx: *anyopaque, copy_stream: ?cuda.Stream) bool {
        const self: *Voxtream3Tts = @ptrCast(@alignCast(ctx));
        if (!self.mu.tryLock()) return false;
        defer self.mu.unlock(self.io);
        self.ensureOnGpuInternal(copy_stream, false) catch return false;
        return true;
    }

    /// Stages pinned host mirrors on first call and DMAs weights + work buffers onto GPU
    /// under the 22 GiB safety ceiling.
    pub fn ensureOnGpu(self: *Voxtream3Tts) Error!void {
        return self.ensureOnGpuInternal(self.stream, true);
    }

    fn ensureOnGpuInternal(self: *Voxtream3Tts, transfer_stream: ?cuda.Stream, invoke_hook: bool) Error!void {
        if (self.isOnGpu()) return;

        const need = self.requiredVramBytes();
        if (invoke_hook) {
            if (self.residency_hook) |hook| {
                _ = hook.acquireFn(hook.ctx, need);
            }
        }

        // Enforce hard card-wide VRAM safety ceiling (`<= 22 GiB`).
        try cuda.transfer.checkVramCeiling(self.vram_ceiling_bytes, need);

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
                errdefer cuda.memory.freeHost(hb) catch |err| log.warn("voxtream3 freeHost cpu errdefer failed: {t}", .{err});
                try packCpuGpuWeights(raw, &self.cpu_sf, &self.cpu_refs, hb);
                self.pinned_cpu = hb;
            }
        }
        if (self.pinned_temp == null) {
            const hb = try cuda.memory.allocHost(self.temp_refs.total_bytes);
            errdefer cuda.memory.freeHost(hb) catch |err| log.warn("voxtream3 freeHost temp errdefer failed: {t}", .{err});
            try packTempStack(self.gpa, self.io, &self.manifest.temp_former, &self.temp_refs, hb);
            self.pinned_temp = hb;
        }
        if (self.pinned_dep == null) {
            const hb = try cuda.memory.allocHost(self.dep_refs.total_bytes);
            errdefer cuda.memory.freeHost(hb) catch |err| log.warn("voxtream3 freeHost dep errdefer failed: {t}", .{err});
            try packDepStack(self.gpa, self.io, &self.manifest.dep_former, &self.dep_refs, hb);
            self.pinned_dep = hb;
        }
        if (self.pinned_mog == null) {
            const hb = try cuda.memory.allocHost(self.mog_refs.total_bytes);
            errdefer cuda.memory.freeHost(hb) catch |err| log.warn("voxtream3 freeHost mog errdefer failed: {t}", .{err});
            try packMogStack(self.gpa, self.io, &self.manifest.mog_head, &self.mog_refs, hb);
            self.pinned_mog = hb;
        }

        errdefer self.evictFromGpu();

        self.gpu_cpu = try uploadPinned(self.pinned_cpu.?, transfer_stream);
        self.gpu_temp = try uploadPinned(self.pinned_temp.?, transfer_stream);
        self.gpu_dep = try uploadPinned(self.pinned_dep.?, transfer_stream);
        self.gpu_mog = try uploadPinned(self.pinned_mog.?, transfer_stream);
        self.gpu_work = try cuda.memory.alloc(WorkLayout.init(0).total_bytes);
        if (transfer_stream) |s| try s.synchronize();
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
        sreq: audio.StreamSpeechOptions,
        feed: *audio.TextStreamFeed,
        sink: audio.AlignedPcmSink,
        cancel_flag: *const std.atomic.Value(bool),
    ) audio.BackendError!void {
        const self: *Voxtream3Tts = @ptrCast(@alignCast(raw_ctx));
        const seed = self.next_seed.fetchAdd(1, .monotonic);
        const defaults: SynthesizeOptions = .{};
        const style_opt = parseInlineVoiceStyle(sreq.voice);
        const sp = if (style_opt) |s| s.params() else audio.VoiceStyle.neutral.params();
        const speaking_rate: ?f32 = if (sreq.speaking_rate) |sr|
            std.math.clamp(sr, 2.0, 6.0)
        else if (@abs(sreq.speed - 1.0) > 0.01)
            std.math.clamp(sreq.speed * 4.0, 2.0, 6.0)
        else
            sp.speaking_rate;
        self.synthesizeStreamWithOptions(gpa, sreq.voice, sreq.language, feed, sink, cancel_flag, .{
            .seed = seed,
            .temperature = sreq.temperature orelse (if (style_opt != null) sp.temperature else defaults.temperature),
            .shift_temperature = sreq.shift_temperature,
            .top_p = sreq.top_p orelse defaults.top_p,
            .cfg_gamma = sreq.cfg_gamma orelse (if (style_opt != null) sp.cfg_gamma else defaults.cfg_gamma),
            .use_rate_cfg_gamma = (sreq.cfg_gamma == null and style_opt == null),
            .mog_cfg_gamma = sreq.mog_cfg_gamma orelse defaults.mog_cfg_gamma,
            .speaking_rate = speaking_rate,
        }) catch |err| switch (err) {
            error.Aborted => return error.Aborted,
            error.MissingVoicePrompt => return error.UnsupportedVoice,
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                log.err("voxtream3 stream synthesize failed: {t}", .{err});
                return error.BackendFailed;
            },
        };
    }

    fn nsToMs(a: i96, b: i96) f64 {
        return if (b > a) @as(f64, @floatFromInt(b - a)) / 1_000_000.0 else 0.0;
    }

    /// Embeds phoneme rows `[p_start..total_l]` (with per-row `lang_id`, `#104`) and runs 6L `phone_former`,
    /// writing results into `emb_full` (stride `emb_stride` rows per batch).
    /// Returns whether the cached prompt prefix in `slot` was hit.
    fn refreshPhoneEmbeddings(
        self: *Voxtream3Tts,
        wl: WorkLayout,
        cpu_host: []const u8,
        rows_slice: []const phonemizer.PhoneRow,
        row_langs: []const u32,
        override_tokens: ?[]const i32,
        total_l: u32,
        prompt_len: u32,
        prefix_len: u32,
        can_cache_prefix: bool,
        slot: *PrefixCacheSlot,
        lang_key: u32,
        in_buf: []f32,
        out_buf: []f32,
        emb_full: []f32,
        emb_stride: u32,
    ) cuda.Error!bool {
        const phone_prefix_hit = can_cache_prefix and
            slot.prefix_len == prefix_len and
            slot.gpu_phone_prefix_k != null and slot.gpu_phone_prefix_v != null;
        const p_start: u32 = if (phone_prefix_hit) prefix_len else 0;
        const p_run: u32 = total_l - p_start;
        const in_slice = in_buf[0 .. @as(usize, 2) * @as(usize, p_run) * d_model];
        @memset(in_slice, 0.0);

        for (0..2) |b| {
            for (0..p_run) |ti| {
                const t = p_start + ti;
                const dst = in_slice[(b * p_run + ti) * d_model ..][0..d_model];
                var row: phonemizer.PhoneRow = undefined;
                if (override_tokens) |ov| {
                    const base = (b * total_l + t) * phonemizer.num_streams;
                    for (0..phonemizer.num_streams) |s| row[s] = @intCast(ov[base + s]);
                } else {
                    row = if (b == 0 or t < prompt_len)
                        rows_slice[t]
                    else
                        .{ phonemizer.root_unk, 0, 0, 0, 0, 0, 0 };
                }
                const lid: u32 = if (b == 0)
                    (if (t < row_langs.len and t >= prompt_len) row_langs[t] else lang_key)
                else
                    0;
                addBf16Row(dst, cpu_host, self.cpu_host_refs.phone_emb, row[0], d_model);
                for (0..6) |attr_idx| {
                    const attr_tok: u32 = @as(u32, row[1 + attr_idx]) + phone_attr_offsets[attr_idx];
                    addBf16Row(dst, cpu_host, self.cpu_host_refs.phone_attr_emb, attr_tok, d_model);
                }
                addBf16Row(dst, cpu_host, self.cpu_host_refs.lang_emb, lid, d_model);
            }
        }
        const out_slice = out_buf[0 .. @as(usize, 2) * @as(usize, p_run) * d_model];
        try self.runPhoneFormer(
            wl,
            slot,
            in_slice,
            total_l,
            p_start,
            if (can_cache_prefix and !phone_prefix_hit) prefix_len else 0,
            out_slice,
        );
        for (0..2) |b| {
            const dst = emb_full[(b * emb_stride + p_start) * d_model ..][0 .. p_run * d_model];
            const src = out_slice[(b * p_run) * d_model ..][0 .. p_run * d_model];
            @memcpy(dst, src);
        }
        return phone_prefix_hit;
    }

    fn buildTempPrefillInput(
        dst_buf: []f32,
        phone_emb_host: []const f32,
        phone_stride: u32,
        prompt_audio_only: []const f32,
        prompt_len: u32,
        prefill_start: u32,
        prefill_len: u32,
    ) void {
        for (0..2) |b| {
            for (0..prefill_len) |ti| {
                const t = prefill_start + ti;
                const dst = dst_buf[(b * prefill_len + ti) * d_model ..][0..d_model];
                const pe = phone_emb_host[(b * phone_stride + t) * d_model ..][0..d_model];
                const au = prompt_audio_only[(b * prompt_len + t) * d_model ..][0..d_model];
                for (0..d_model) |d| dst[d] = pe[d] + pe[d] + au[d];
            }
        }
    }

    const FrameDecodeOut = struct {
        c0: u32,
        pred_shift: u32,
        ar_tokens: [3]u32,
        acoustic_latent: [mog_latent_dim]f32,
    };

    /// Runs one autoregressive step (single-row `temp_former` when `step > 0` or already-prefilled
    /// logits/hidden from `step == 0`), samples `c0` + `pred_shift`, and runs `dep_former` + `mog_head`.
    fn runPostTempStep(
        self: *Voxtream3Tts,
        wl: WorkLayout,
        cpu_host: []const u8,
        spk_proj_host: *const [2 * d_model]f32,
        last_h_host: *const [2 * d_model]f32,
        c0_logits_host: *const [2 * sem_head_rows]f32,
        opts: SynthesizeOptions,
        rate_state: ?*SpeakingRateState,
        rng: std.Random,
        last_latent_input: *[d_model]f32,
        last_frame_tokens: *[4]u32,
    ) Error!FrameDecodeOut {
        const sem_sample = ops.sampleSemanticToken(c0_logits_host, .{
            .greedy = opts.greedy,
            .temperature = opts.temperature,
            .shift_temperature = opts.shift_temperature,
            .top_p = opts.top_p,
            .top_k = opts.top_k,
            .cfg_gamma = opts.cfg_gamma,
            .use_rate_cfg_gamma = opts.use_rate_cfg_gamma,
        }, if (rate_state) |rs| rs else null, rng);
        if (rate_state) |rs| rs.record(sem_sample.pred_shift);

        var last_h_spk: [2 * d_model]f32 = last_h_host.*;
        for (0..d_model) |d| last_h_spk[d] += spk_proj_host[d];

        var ar_tokens: [3]u32 = undefined;
        var acoustic_latent: [mog_latent_dim]f32 = undefined;
        try self.runDepAndMog(
            wl,
            cpu_host,
            &last_h_spk,
            sem_sample.c0,
            opts,
            &ar_tokens,
            last_latent_input,
            &acoustic_latent,
        );
        last_frame_tokens.* = .{ sem_sample.c0, ar_tokens[0], ar_tokens[1], ar_tokens[2] };
        return .{
            .c0 = sem_sample.c0,
            .pred_shift = sem_sample.pred_shift,
            .ar_tokens = ar_tokens,
            .acoustic_latent = acoustic_latent,
        };
    }

    fn buildDecodeStepInput(
        self: *const Voxtream3Tts,
        cpu_host: []const u8,
        phone_emb_host: []const f32,
        phone_stride: u32,
        phone_idx_pair: [2]u32,
        last_latent_input: *const [d_model]f32,
        last_frame_tokens: *const [4]u32,
        step_in_host: *[2 * d_model]f32,
    ) void {
        @memset(step_in_host, 0.0);
        for (0..2) |b| {
            const dst = step_in_host[b * d_model ..][0..d_model];
            const p0 = phone_emb_host[(b * phone_stride + phone_idx_pair[0]) * d_model ..][0..d_model];
            const p1 = phone_emb_host[(b * phone_stride + phone_idx_pair[1]) * d_model ..][0..d_model];
            for (0..d_model) |d| dst[d] = p0[d] + p1[d] + last_latent_input[d];
            for (0..num_embedded_codebooks) |cb| {
                const tok = last_frame_tokens[cb];
                addBf16Row(dst, cpu_host, self.cpu_host_refs.audio_emb, @as(u32, @intCast(cb)) * audio_vocab_size + tok, d_model);
            }
        }
    }

    fn drainFeedChunks(
        self: *Voxtream3Tts,
        gpa: Allocator,
        ph_ptr: *phonemizer.EspeakPhonemizer,
        lang_str: []const u8,
        lang_key: u32,
        en_lang_id: u32,
        switch_lang_emb: bool,
        feed: *audio.TextStreamFeed,
        pending_chunks: *std.ArrayList(audio.TextChunk),
        owned_rows: *std.ArrayList(phonemizer.PhoneRow),
        owned_row_langs: *std.ArrayList(u32),
        row_src_end: *std.ArrayList(u32),
        total_text_bytes: *usize,
        last_src_end: *u32,
        wait_if_empty: bool,
        cancel_flag: *const std.atomic.Value(bool),
    ) Error!bool {
        const st = try feed.drain(gpa, pending_chunks, wait_if_empty);
        if (st.aborted or cancel_flag.load(.acquire)) return error.Aborted;
        for (pending_chunks.items) |ch| {
            defer feed.gpa.free(ch.text);
            total_text_bytes.* += ch.text.len;
            last_src_end.* = @max(last_src_end.*, ch.src_end);
            var enc = try self.manifest.vocab.encodeTextRich(gpa, ph_ptr, lang_str, ch.text, .{
                .lexicon = &self.lexicon,
                .base_lang_id = lang_key,
                .en_lang_id = en_lang_id,
                .switch_lang_emb = switch_lang_emb,
                .spoken_form_fr = true,
            });
            defer enc.deinit(gpa);
            const avail = max_phone_seq - 1 - owned_rows.items.len;
            const keep = @min(enc.rows.len, avail);
            try owned_rows.appendSlice(gpa, enc.rows[0..keep]);
            try owned_row_langs.appendSlice(gpa, enc.row_langs[0..keep]);
            for (0..keep) |_| try row_src_end.append(gpa, ch.src_end);
        }
        pending_chunks.clearRetainingCapacity();
        return st.finished;
    }

    fn emitAlignedPcm(sink: audio.AlignedPcmSink, pcm: []const f32, spoken_end: u32) Error!void {
        sink.onChunk(sink.ctx, pcm, output_sample_rate, spoken_end) catch |err| switch (err) {
            error.Aborted => return error.Aborted,
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.Aborted,
        };
    }

    fn emitPcm(sink: audio.PcmSink, pcm: []const f32) Error!void {
        sink.onChunk(sink.ctx, pcm, output_sample_rate) catch |err| switch (err) {
            error.Aborted => return error.Aborted,
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.Aborted,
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
        const resolved = try self.resolveVoiceWithStyle(voice, null);
        const prompt = resolved.prompt;
        try self.ensureOnGpu();
        const t_after_ensure = std.Io.Clock.awake.now(self.io).nanoseconds;
        defer {
            if (!self.keep_warm_in_vram) self.evictFromGpu();
            if (self.residency_hook) |hook| hook.releaseFn(hook.ctx, self.keep_warm_in_vram);
        }

        const wl = WorkLayout.init(self.gpu_work.?);
        const cpu_host = self.host_cpu_tables.?;
        const prompt_len: u32 = prompt.num_frames + 1;
        if (prompt_len >= 512) return error.SequenceTooLong;

        const lang_str = language orelse "fr";
        const lang_key: u32 = self.manifest.languageId(lang_str);
        const en_lang_id: u32 = self.manifest.languageId("en");
        const voice_key: usize = @intFromPtr(prompt.audio_tokens.ptr);
        const pslot = self.findOrAllocPrefixSlot(voice_key, lang_key);
        try self.ensureVoicePromptAudioCache(gpa, wl, cpu_host, prompt, prompt_len, pslot);
        const spk_proj_host = pslot.spk_proj_host;
        const prompt_audio_only = pslot.prompt_audio_host.?;
        const ph_ptr = &(self.espeak orelse return error.LibraryNotFound);

        var owned_rows: std.ArrayList(phonemizer.PhoneRow) = .empty;
        defer owned_rows.deinit(gpa);
        var owned_row_langs: std.ArrayList(u32) = .empty;
        defer owned_row_langs.deinit(gpa);
        var row_src_end: std.ArrayList(u32) = .empty;
        defer row_src_end.deinit(gpa);
        try owned_rows.ensureTotalCapacity(gpa, max_phone_seq);
        try owned_row_langs.ensureTotalCapacity(gpa, max_phone_seq);
        try row_src_end.ensureTotalCapacity(gpa, max_phone_seq);

        try owned_rows.append(gpa, .{ phonemizer.root_bos, 0, 0, 0, 0, 0, 0 });
        try owned_row_langs.append(gpa, lang_key);
        try row_src_end.append(gpa, 0);
        for (1..prompt_len) |_| {
            try owned_rows.append(gpa, .{ phonemizer.root_prompt, 0, 0, 0, 0, 0, 0 });
            try owned_row_langs.append(gpa, lang_key);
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

        while (owned_rows.items.len == prompt_len and !feed_finished) {
            if (cancel_flag.load(.acquire)) return error.Aborted;
            feed_finished = try self.drainFeedChunks(
                gpa,
                ph_ptr,
                lang_str,
                lang_key,
                en_lang_id,
                opts.code_switch_lang_emb,
                feed,
                &pending_chunks,
                &owned_rows,
                &owned_row_langs,
                &row_src_end,
                &total_text_bytes,
                &last_src_end,
                true,
                cancel_flag,
            );
        }
        if (owned_rows.items.len == prompt_len) return;

        if (feed_finished and !eos_appended) {
            try owned_rows.append(gpa, .{ phonemizer.root_eos, 0, 0, 0, 0, 0, 0 });
            try owned_row_langs.append(gpa, lang_key);
            try row_src_end.append(gpa, last_src_end);
            eos_appended = true;
        }

        const can_cache_prefix = (prompt_len > 31);
        const prefix_len: u32 = if (can_cache_prefix) prompt_len - 31 else 0;

        const phone_emb_host = try gpa.alloc(f32, @as(usize, 2) * @as(usize, max_phone_seq) * d_model);
        defer gpa.free(phone_emb_host);
        const phone_in_scratch = try gpa.alloc(f32, @as(usize, 2) * @as(usize, max_phone_seq) * d_model);
        defer gpa.free(phone_in_scratch);
        const phone_out_scratch = try gpa.alloc(f32, @as(usize, 2) * @as(usize, max_phone_seq) * d_model);
        defer gpa.free(phone_out_scratch);

        var phone_runs: u32 = 1;
        var encoded_len: u32 = @intCast(owned_rows.items.len);
        _ = try self.refreshPhoneEmbeddings(
            wl,
            cpu_host,
            owned_rows.items,
            owned_row_langs.items,
            null,
            encoded_len,
            prompt_len,
            prefix_len,
            can_cache_prefix,
            pslot,
            lang_key,
            phone_in_scratch,
            phone_out_scratch,
            phone_emb_host,
            max_phone_seq,
        );
        const t_after_phone = std.Io.Clock.awake.now(self.io).nanoseconds;

        const prefix_hit = can_cache_prefix and
            pslot.prefix_len == prefix_len and
            pslot.gpu_prefix_k != null and pslot.gpu_prefix_v != null;
        if (can_cache_prefix) {
            if (prefix_hit) self.prefix_cache_hits += 1 else self.prefix_cache_misses += 1;
        }
        const prefill_start: u32 = if (prefix_hit) prefix_len else 0;
        const prefill_len: u32 = prompt_len - prefill_start;

        const temp_in_prefill = try gpa.alloc(f32, @as(usize, 2) * @as(usize, prefill_len) * d_model);
        defer gpa.free(temp_in_prefill);
        buildTempPrefillInput(temp_in_prefill, phone_emb_host, max_phone_seq, prompt_audio_only, prompt_len, prefill_start, prefill_len);

        const retry_budget: u32 = if (!opts.greedy) opts.start_retry_frames else 0;
        const total_attempts: u32 = if (retry_budget > 0 and opts.start_retry_attempts > 1) opts.start_retry_attempts else 1;
        const lead_in_keep: usize = @intCast(opts.start_lead_in_frames);
        const max_steps: u32 = if (opts.max_steps > 0) opts.max_steps else 3750;

        const OpeningStreamFrame = struct {
            pcm: [mimi_mod.frame_samples]f32,
            spoken_end: u32,
        };
        var opening_buf: std.ArrayList(OpeningStreamFrame) = .empty;
        defer opening_buf.deinit(gpa);

        var last_h_host: [2 * d_model]f32 = undefined;
        var c0_logits_host: [2 * sem_head_rows]f32 = undefined;
        var step_in_host: [2 * d_model]f32 = undefined;
        var pcm_buf: [mimi_mod.frame_samples]f32 = undefined;

        var t_after_prefill: i96 = t_after_phone;
        var t_first_audio: ?i96 = null;
        var first_audio_silent_frames: usize = 0;
        var emitted_frames: u32 = 0;
        var final_attempts: u32 = 0;
        defer {
            const t_end = std.Io.Clock.awake.now(self.io).nanoseconds;
            log.info(
                "stream ttfa={d:.1}ms (ensure={d:.1}ms[{s}] phone0={d:.1}ms prefill={d:.1}ms[{s}] first_frames={d:.1}ms) opening_silent={d} attempts={d} phone_runs={d} frames={d} total={d:.1}ms bytes={d}",
                .{
                    if (t_first_audio) |tfa| nsToMs(t_start, tfa) else nsToMs(t_start, t_end),
                    nsToMs(t_start, t_after_ensure),
                    if (was_on_gpu) "warm" else "cold",
                    nsToMs(t_after_ensure, t_after_phone),
                    nsToMs(t_after_phone, t_after_prefill),
                    if (prefix_hit) "hit" else "miss",
                    if (t_first_audio) |tfa| nsToMs(t_after_prefill, tfa) else 0.0,
                    first_audio_silent_frames,
                    final_attempts,
                    phone_runs,
                    emitted_frames,
                    nsToMs(t_start, t_end),
                    total_text_bytes,
                },
            );
        }

        var attempt: u32 = 0;
        while (attempt < total_attempts) : (attempt += 1) {
            final_attempts = attempt + 1;
            const is_last_attempt = (attempt + 1 == total_attempts);
            const active_retry_budget: u32 = if (retry_budget > 0 and !is_last_attempt) retry_budget else 0;

            const cur_prefix_hit = prefix_hit or (attempt > 0 and can_cache_prefix and pslot.gpu_prefix_k != null and pslot.gpu_prefix_v != null);
            if (cur_prefix_hit) try restorePrefixKv(wl, pslot.gpu_prefix_k.?, pslot.gpu_prefix_v.?, prefix_len, self.stream);
            try self.mimi.resetStreaming();
            opening_buf.clearRetainingCapacity();
            self.state_counter.clearRetainingCapacity();

            var prng = std.Random.DefaultPrng.init(opts.seed +% @as(u64, attempt) *% 1_000_003);
            const rng = prng.random();

            var kv_pos: u32 = 0;
            var cursor: PhoneCursor = .{
                .max_idx = prompt_len - 1,
                .pair = .{ prompt_len - 1, prompt_len - 1 },
                .eos_idx = max_steps,
            };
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

                if (step > 0 and !eos_appended) {
                    const need_wait = (cursor.max_idx + 2 >= encoded_len) and (owned_rows.items.len == encoded_len);
                    feed_finished = try self.drainFeedChunks(
                        gpa,
                        ph_ptr,
                        lang_str,
                        lang_key,
                        en_lang_id,
                        opts.code_switch_lang_emb,
                        feed,
                        &pending_chunks,
                        &owned_rows,
                        &owned_row_langs,
                        &row_src_end,
                        &total_text_bytes,
                        &last_src_end,
                        need_wait,
                        cancel_flag,
                    );
                    if ((feed_finished or owned_rows.items.len + 1 >= max_phone_seq) and !eos_appended) {
                        try owned_rows.append(gpa, .{ phonemizer.root_eos, 0, 0, 0, 0, 0, 0 });
                        try owned_row_langs.append(gpa, lang_key);
                        try row_src_end.append(gpa, last_src_end);
                        eos_appended = true;
                    }
                    // Refresh `phone_former` lazily as cursor nears the end of encoded rows
                    // (avoid rewriting live contextual embeddings mid-word on every chunk).
                    if (owned_rows.items.len > encoded_len and (eos_appended or cursor.max_idx + 8 >= encoded_len)) {
                        encoded_len = @intCast(owned_rows.items.len);
                        _ = try self.refreshPhoneEmbeddings(
                            wl,
                            cpu_host,
                            owned_rows.items,
                            owned_row_langs.items,
                            null,
                            encoded_len,
                            prompt_len,
                            prefix_len,
                            can_cache_prefix,
                            pslot,
                            lang_key,
                            phone_in_scratch,
                            phone_out_scratch,
                            phone_emb_host,
                            max_phone_seq,
                        );
                        phone_runs += 1;
                    }
                }

                const p_bias: f32 = if (step >= 625) 1.0 else 0.0;
                if (step == 0) {
                    const run_prefill_start: u32 = if (cur_prefix_hit) prefix_len else prefill_start;
                    const run_prefill_len: u32 = prompt_len - run_prefill_start;
                    if (run_prefill_start == prefill_start) {
                        try self.runTempFormer(wl, temp_in_prefill, prefill_len, prefill_start, prompt_len, 0.0, &last_h_host, &c0_logits_host);
                    } else {
                        const retry_in = try gpa.alloc(f32, @as(usize, 2) * @as(usize, run_prefill_len) * d_model);
                        defer gpa.free(retry_in);
                        for (0..2) |b| {
                            const src = temp_in_prefill[(b * prefill_len + prefix_len) * d_model ..][0 .. run_prefill_len * d_model];
                            const dst = retry_in[(b * run_prefill_len) * d_model ..][0 .. run_prefill_len * d_model];
                            @memcpy(dst, src);
                        }
                        try self.runTempFormer(wl, retry_in, run_prefill_len, run_prefill_start, prompt_len, 0.0, &last_h_host, &c0_logits_host);
                    }
                    if (can_cache_prefix and !cur_prefix_hit) try self.savePrefixKv(wl, pslot, prefix_len);
                    if (attempt == 0) t_after_prefill = std.Io.Clock.awake.now(self.io).nanoseconds;
                    kv_pos = prompt_len;
                } else {
                    self.buildDecodeStepInput(cpu_host, phone_emb_host, max_phone_seq, cursor.pair, &last_latent_input, &last_frame_tokens, &step_in_host);
                    if (kv_pos >= max_audio_seq) break;
                    try self.runTempFormer(wl, &step_in_host, 1, kv_pos, prompt_len, p_bias, &last_h_host, &c0_logits_host);
                    kv_pos += 1;
                }

                const frame = try self.runPostTempStep(
                    wl,
                    cpu_host,
                    &spk_proj_host,
                    &last_h_host,
                    &c0_logits_host,
                    opts,
                    if (rate_state) |*rs| rs else null,
                    rng,
                    &last_latent_input,
                    &last_frame_tokens,
                );

                if (step >= audio_delay_frames) {
                    try self.mimi.decodeFrame(&self.mimi_fns, prev_sem_code, &frame.acoustic_latent, self.mimi_latent_scale, &pcm_buf, null);
                    const has_speech = frameHasSpeech(&pcm_buf);
                    if (speech_onset_idx == null and has_speech) speech_onset_idx = step;
                    const spoken_end = row_src_end.items[@min(cursor.max_idx, row_src_end.items.len - 1)];
                    if (started_stream) {
                        if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                        emitted_frames += 1;
                        try emitAlignedPcm(sink, &pcm_buf, spoken_end);
                    } else if (has_speech) {
                        started_stream = true;
                        first_audio_silent_frames = opening_buf.items.len;
                        if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                        const keep_start = if (opening_buf.items.len > lead_in_keep) opening_buf.items.len - lead_in_keep else 0;
                        for (opening_buf.items[keep_start..]) |*held| {
                            emitted_frames += 1;
                            try emitAlignedPcm(sink, &held.pcm, held.spoken_end);
                        }
                        opening_buf.clearRetainingCapacity();
                        emitted_frames += 1;
                        try emitAlignedPcm(sink, &pcm_buf, spoken_end);
                    } else if (active_retry_budget > 0 and opening_buf.items.len >= active_retry_budget) {
                        draw_failed_silent = true;
                        break;
                    } else {
                        try opening_buf.append(gpa, .{ .pcm = pcm_buf, .spoken_end = spoken_end });
                    }
                }
                prev_sem_code = frame.c0;

                if (try cursor.advance(self.gpa, &self.state_counter, step, frame.pred_shift, encoded_len, eos_appended, speech_onset_idx)) break;
            }

            if (started_stream) return;
            if (!draw_failed_silent and is_last_attempt) {
                first_audio_silent_frames = opening_buf.items.len;
                if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                for (opening_buf.items) |*held| {
                    emitted_frames += 1;
                    try emitAlignedPcm(sink, &held.pcm, held.spoken_end);
                }
                return;
            }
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
                log.err("voxtream3 warm failed: {t}", .{err});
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
        const resolved = try self.resolveVoiceWithStyle(voice, null);
        const prompt = resolved.prompt;
        const prompt_len: u32 = prompt.num_frames + 1;
        if (prompt_len >= 512) return error.SequenceTooLong;

        const lang_str = language orelse "fr";
        const lang_key: u32 = self.manifest.languageId(lang_str);
        const voice_key: usize = @intFromPtr(prompt.audio_tokens.ptr);
        const prefix_len: u32 = if (prompt_len > 31) prompt_len - 31 else 0;

        const existing_slot = self.findPrefixSlot(voice_key, lang_key);
        const already_warm = was_on_gpu and existing_slot != null and
            existing_slot.?.prompt_audio_host != null and
            existing_slot.?.prompt_len == prompt_len and
            (prefix_len == 0 or (existing_slot.?.prefix_len == prefix_len and
                existing_slot.?.gpu_phone_prefix_k != null and
                existing_slot.?.gpu_prefix_k != null));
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
        const pslot = self.findOrAllocPrefixSlot(voice_key, lang_key);
        try self.ensureVoicePromptAudioCache(gpa, wl, cpu_host, prompt, prompt_len, pslot);

        if (prefix_len > 0 and (pslot.prefix_len != prefix_len or pslot.gpu_phone_prefix_k == null or pslot.gpu_prefix_k == null)) {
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
            try self.runPhoneFormer(wl, pslot, phone_in, phone_total_len, 0, prefix_len, phone_emb);

            const prompt_audio_only = pslot.prompt_audio_host.?;
            const temp_in = try gpa.alloc(f32, @as(usize, 2) * @as(usize, prompt_len) * d_model);
            defer gpa.free(temp_in);
            buildTempPrefillInput(temp_in, phone_emb, phone_total_len, prompt_audio_only, prompt_len, 0, prompt_len);
            var dummy_h: [2 * d_model]f32 = undefined;
            var dummy_logits: [2 * sem_head_rows]f32 = undefined;
            try self.runTempFormer(wl, temp_in, prompt_len, 0, prompt_len, 0.0, &dummy_h, &dummy_logits);
            try self.savePrefixKv(wl, pslot, prefix_len);
        }

        const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const ms: f64 = if (t1 > t0) @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0 else 0.0;
        log.info("warm voice={s} lang={s} was_cold={} elapsed={d:.1}ms", .{ voice, lang_str, !was_on_gpu, ms });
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
        const defaults: SynthesizeOptions = .{};
        const style_opt: ?audio.VoiceStyle = if (req.style) |s|
            audio.VoiceStyle.parse(s)
        else
            parseInlineVoiceStyle(req.voice);
        const sp = if (style_opt) |s| s.params() else audio.VoiceStyle.neutral.params();
        const speaking_rate: ?f32 = if (req.speaking_rate) |sr|
            std.math.clamp(sr, 2.0, 6.0)
        else if (@abs(req.speed - 1.0) > 0.01)
            std.math.clamp(req.speed * 4.0, 2.0, 6.0)
        else
            sp.speaking_rate;
        self.synthesizeWithOptions(gpa, req, sink, cancel_flag, .{
            .seed = seed,
            .temperature = req.temperature orelse (if (style_opt != null) sp.temperature else defaults.temperature),
            .shift_temperature = req.shift_temperature,
            .top_p = req.top_p orelse defaults.top_p,
            .cfg_gamma = req.cfg_gamma orelse (if (style_opt != null) sp.cfg_gamma else defaults.cfg_gamma),
            .use_rate_cfg_gamma = (req.cfg_gamma == null and style_opt == null),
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
                log.err("voxtream3 synthesize failed: {t}", .{err});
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
        const resolved = try self.resolveVoiceWithStyle(req.voice, req.style);
        const prompt = resolved.prompt;
        try self.ensureOnGpu();
        const t_after_ensure = std.Io.Clock.awake.now(self.io).nanoseconds;
        defer {
            if (!self.keep_warm_in_vram) self.evictFromGpu();
            if (self.residency_hook) |hook| hook.releaseFn(hook.ctx, self.keep_warm_in_vram);
        }

        const wl = WorkLayout.init(self.gpu_work.?);
        const cpu_host = self.host_cpu_tables.?;
        const prompt_len: u32 = prompt.num_frames + 1;
        if (prompt_len >= 512) return error.SequenceTooLong;

        const lang_str = req.language orelse "fr";
        const lang_key: u32 = self.manifest.languageId(lang_str);
        const en_lang_id: u32 = self.manifest.languageId("en");

        var owned_rows: std.ArrayList(phonemizer.PhoneRow) = .empty;
        defer owned_rows.deinit(gpa);
        var owned_row_langs: std.ArrayList(u32) = .empty;
        defer owned_row_langs.deinit(gpa);

        const phone_total_len: u32 = blk: {
            if (opts.override_phone_tokens) |ov| {
                const l = opts.override_phone_len;
                if (l == 0 or l > max_phone_seq or ov.len != @as(usize, 2) * @as(usize, l) * phonemizer.num_streams) {
                    return error.InvalidConfig;
                }
                break :blk l;
            }
            try owned_rows.append(gpa, .{ phonemizer.root_bos, 0, 0, 0, 0, 0, 0 });
            try owned_row_langs.append(gpa, lang_key);
            for (1..prompt_len) |_| {
                try owned_rows.append(gpa, .{ phonemizer.root_prompt, 0, 0, 0, 0, 0, 0 });
                try owned_row_langs.append(gpa, lang_key);
            }
            const ph_ptr = &(self.espeak orelse return error.LibraryNotFound);
            var enc = try self.manifest.vocab.encodeTextRich(gpa, ph_ptr, lang_str, req.input, .{
                .lexicon = &self.lexicon,
                .base_lang_id = lang_key,
                .en_lang_id = en_lang_id,
                .switch_lang_emb = opts.code_switch_lang_emb,
                .spoken_form_fr = true,
            });
            defer enc.deinit(gpa);
            const keep = @min(enc.rows.len, max_phone_seq - prompt_len - 1);
            try owned_rows.appendSlice(gpa, enc.rows[0..keep]);
            try owned_row_langs.appendSlice(gpa, enc.row_langs[0..keep]);
            try owned_rows.append(gpa, .{ phonemizer.root_eos, 0, 0, 0, 0, 0, 0 });
            try owned_row_langs.append(gpa, lang_key);
            break :blk @intCast(owned_rows.items.len);
        };
        const t_after_phonemize = std.Io.Clock.awake.now(self.io).nanoseconds;

        const voice_key: usize = @intFromPtr(prompt.audio_tokens.ptr);
        const pslot = self.findOrAllocPrefixSlot(voice_key, lang_key);
        try self.ensureVoicePromptAudioCache(gpa, wl, cpu_host, prompt, prompt_len, pslot);
        const spk_proj_host = pslot.spk_proj_host;
        const prompt_audio_only = pslot.prompt_audio_host.?;

        const can_cache_prefix = (opts.override_phone_tokens == null) and (prompt_len > 31);
        const prefix_len: u32 = if (can_cache_prefix) prompt_len - 31 else 0;
        const phone_buf_elems: usize = @as(usize, 2) * @as(usize, phone_total_len) * d_model;
        const phone_in_scratch = try gpa.alloc(f32, phone_buf_elems);
        defer gpa.free(phone_in_scratch);
        const phone_out_scratch = try gpa.alloc(f32, phone_buf_elems);
        defer gpa.free(phone_out_scratch);
        const phone_emb_host = try gpa.alloc(f32, phone_buf_elems);
        defer gpa.free(phone_emb_host);

        const phone_prefix_hit = try self.refreshPhoneEmbeddings(
            wl,
            cpu_host,
            owned_rows.items,
            owned_row_langs.items,
            opts.override_phone_tokens,
            phone_total_len,
            prompt_len,
            prefix_len,
            can_cache_prefix,
            pslot,
            lang_key,
            phone_in_scratch,
            phone_out_scratch,
            phone_emb_host,
            phone_total_len,
        );
        const t_after_phone = std.Io.Clock.awake.now(self.io).nanoseconds;

        if (opts.trace) |tr| {
            if (tr.phone_emb) |dst| {
                const n = @min(dst.len, phone_emb_host.len);
                @memcpy(dst[0..n], phone_emb_host[0..n]);
            }
        }

        const prefix_hit = can_cache_prefix and
            pslot.prefix_len == prefix_len and
            pslot.gpu_prefix_k != null and pslot.gpu_prefix_v != null;
        if (can_cache_prefix) {
            if (prefix_hit) self.prefix_cache_hits += 1 else self.prefix_cache_misses += 1;
        }
        const prefill_start: u32 = if (prefix_hit) prefix_len else 0;
        const prefill_len: u32 = prompt_len - prefill_start;

        const temp_in_prefill = try gpa.alloc(f32, @as(usize, 2) * @as(usize, prefill_len) * d_model);
        defer gpa.free(temp_in_prefill);
        buildTempPrefillInput(temp_in_prefill, phone_emb_host, phone_total_len, prompt_audio_only, prompt_len, prefill_start, prefill_len);

        const retry_budget: u32 = if (!opts.greedy and opts.trace == null) opts.start_retry_frames else 0;
        const total_attempts: u32 = if (retry_budget > 0 and opts.start_retry_attempts > 1) opts.start_retry_attempts else 1;
        const lead_in_keep: usize = @intCast(opts.start_lead_in_frames);
        const max_steps: u32 = if (opts.max_steps > 0) opts.max_steps else 3750;

        var opening_buf: std.ArrayList([mimi_mod.frame_samples]f32) = .empty;
        defer opening_buf.deinit(gpa);
        var last_h_host: [2 * d_model]f32 = undefined;
        var c0_logits_host: [2 * sem_head_rows]f32 = undefined;
        var step_in_host: [2 * d_model]f32 = undefined;
        var pcm_buf: [mimi_mod.frame_samples]f32 = undefined;

        var t_after_prefill: i96 = t_after_phone;
        var t_first_audio: ?i96 = null;
        var first_audio_silent_frames: usize = 0;
        var emitted_frames: u32 = 0;
        var final_attempts: u32 = 0;
        defer if (opts.trace == null) {
            const t_end = std.Io.Clock.awake.now(self.io).nanoseconds;
            log.info(
                "ttfa={d:.1}ms (ensure={d:.1}ms[{s}] phonemize={d:.1}ms phone={d:.1}ms[{s}] prefill={d:.1}ms[{s}] first_frames={d:.1}ms) opening_silent={d} attempts={d} frames={d} total={d:.1}ms bytes={d}",
                .{
                    if (t_first_audio) |tfa| nsToMs(t_start, tfa) else nsToMs(t_start, t_end),
                    nsToMs(t_start, t_after_ensure),
                    if (was_on_gpu) "warm" else "cold",
                    nsToMs(t_after_ensure, t_after_phonemize),
                    nsToMs(t_after_phonemize, t_after_phone),
                    if (phone_prefix_hit) "hit" else "miss",
                    nsToMs(t_after_phone, t_after_prefill),
                    if (prefix_hit) "hit" else "miss",
                    if (t_first_audio) |tfa| nsToMs(t_after_prefill, tfa) else 0.0,
                    first_audio_silent_frames,
                    final_attempts,
                    emitted_frames,
                    nsToMs(t_start, t_end),
                    req.input.len,
                },
            );
        };

        var attempt: u32 = 0;
        while (attempt < total_attempts) : (attempt += 1) {
            final_attempts = attempt + 1;
            const is_last_attempt = (attempt + 1 == total_attempts);
            const active_retry_budget: u32 = if (retry_budget > 0 and !is_last_attempt) retry_budget else 0;

            const cur_prefix_hit = prefix_hit or (attempt > 0 and can_cache_prefix and pslot.gpu_prefix_k != null and pslot.gpu_prefix_v != null);
            if (cur_prefix_hit) try restorePrefixKv(wl, pslot.gpu_prefix_k.?, pslot.gpu_prefix_v.?, prefix_len, self.stream);

            try self.mimi.resetStreaming();
            opening_buf.clearRetainingCapacity();
            self.state_counter.clearRetainingCapacity();

            var prng = std.Random.DefaultPrng.init(opts.seed +% @as(u64, attempt) *% 1_000_003);
            const rng = prng.random();

            var kv_pos: u32 = 0;
            var cursor: PhoneCursor = .{
                .max_idx = prompt_len - 1,
                .pair = .{ prompt_len - 1, prompt_len - 1 },
                .eos_idx = max_steps,
            };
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

                const p_bias: f32 = if (step >= 625) 1.0 else 0.0;
                if (step == 0) {
                    const run_prefill_start: u32 = if (cur_prefix_hit) prefix_len else prefill_start;
                    const run_prefill_len: u32 = prompt_len - run_prefill_start;
                    if (run_prefill_start == prefill_start) {
                        try self.runTempFormer(wl, temp_in_prefill, prefill_len, prefill_start, prompt_len, 0.0, &last_h_host, &c0_logits_host);
                    } else {
                        const retry_in = try gpa.alloc(f32, @as(usize, 2) * @as(usize, run_prefill_len) * d_model);
                        defer gpa.free(retry_in);
                        for (0..2) |b| {
                            const src = temp_in_prefill[(b * prefill_len + prefix_len) * d_model ..][0 .. run_prefill_len * d_model];
                            const dst = retry_in[(b * run_prefill_len) * d_model ..][0 .. run_prefill_len * d_model];
                            @memcpy(dst, src);
                        }
                        try self.runTempFormer(wl, retry_in, run_prefill_len, run_prefill_start, prompt_len, 0.0, &last_h_host, &c0_logits_host);
                    }
                    if (can_cache_prefix and !cur_prefix_hit) try self.savePrefixKv(wl, pslot, prefix_len);
                    if (attempt == 0) t_after_prefill = std.Io.Clock.awake.now(self.io).nanoseconds;
                    kv_pos = prompt_len;
                } else {
                    self.buildDecodeStepInput(cpu_host, phone_emb_host, phone_total_len, cursor.pair, &last_latent_input, &last_frame_tokens, &step_in_host);
                    if (kv_pos >= max_audio_seq) break;
                    try self.runTempFormer(wl, &step_in_host, 1, kv_pos, prompt_len, p_bias, &last_h_host, &c0_logits_host);
                    kv_pos += 1;
                }

                const frame = try self.runPostTempStep(
                    wl,
                    cpu_host,
                    &spk_proj_host,
                    &last_h_host,
                    &c0_logits_host,
                    opts,
                    if (rate_state) |*rs| rs else null,
                    rng,
                    &last_latent_input,
                    &last_frame_tokens,
                );

                var trace_slot: ?*StepTrace = null;
                if (opts.trace) |tr| {
                    if (tr.steps_written < tr.steps.len) {
                        const slot = &tr.steps[tr.steps_written];
                        slot.step = step;
                        slot.pred_shift = frame.pred_shift;
                        slot.c0 = frame.c0;
                        slot.ar = frame.ar_tokens;
                        slot.temp_h = last_h_host;
                        slot.c0_logits = c0_logits_host;
                        slot.latent_input = last_latent_input;
                        slot.acoustic_latent = frame.acoustic_latent;
                        slot.has_mimi = false;
                        trace_slot = slot;
                        tr.steps_written += 1;
                    }
                }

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
                        &frame.acoustic_latent,
                        self.mimi_latent_scale,
                        &pcm_buf,
                        if (trace_slot != null) &m_trace else null,
                    );
                    if (trace_slot) |slot| {
                        slot.has_mimi = true;
                        slot.mimi_pcm = pcm_buf;
                    }
                    const has_speech = frameHasSpeech(&pcm_buf);
                    if (speech_onset_idx == null and has_speech) speech_onset_idx = step;
                    if (started_stream) {
                        if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                        emitted_frames += 1;
                        try emitPcm(sink, &pcm_buf);
                    } else if (has_speech) {
                        started_stream = true;
                        first_audio_silent_frames = opening_buf.items.len;
                        if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                        const keep_start = if (opening_buf.items.len > lead_in_keep) opening_buf.items.len - lead_in_keep else 0;
                        for (opening_buf.items[keep_start..]) |*held| {
                            emitted_frames += 1;
                            try emitPcm(sink, held);
                        }
                        opening_buf.clearRetainingCapacity();
                        emitted_frames += 1;
                        try emitPcm(sink, &pcm_buf);
                    } else if (active_retry_budget > 0 and opening_buf.items.len >= active_retry_budget) {
                        draw_failed_silent = true;
                        break;
                    } else {
                        try opening_buf.append(gpa, pcm_buf);
                    }
                }
                prev_sem_code = frame.c0;

                if (try cursor.advance(self.gpa, &self.state_counter, step, frame.pred_shift, phone_total_len, true, speech_onset_idx)) break;
            }

            if (started_stream) return;
            if (!draw_failed_silent and is_last_attempt) {
                first_audio_silent_frames = opening_buf.items.len;
                if (t_first_audio == null) t_first_audio = std.Io.Clock.awake.now(self.io).nanoseconds;
                for (opening_buf.items) |*held| {
                    emitted_frames += 1;
                    try emitPcm(sink, held);
                }
                return;
            }
        }
    }

    fn parseInlineVoiceStyle(voice: []const u8) ?audio.VoiceStyle {
        const colon = std.mem.findScalar(u8, voice, ':') orelse return null;
        if (colon + 1 >= voice.len) return null;
        return audio.VoiceStyle.parse(voice[colon + 1 ..]);
    }

    fn tryLoadVoiceByName(self: *Voxtream3Tts, name: []const u8) Allocator.Error!?*const phonemizer.VoicePrompt {
        if (self.voices.getPtr(name)) |p| return p;
        if (self.voices_dir) |dir| {
            const path = try self.gpa.print("{s}/{s}.vxp", .{ dir, name });
            defer self.gpa.free(path);
            self.registerVoiceFile(name, path) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    log.debug("voxtream3: optional voice '{s}' not loaded ({s})", .{ name, @errorName(err) });
                    return null;
                },
            };
            return self.voices.getPtr(name).?;
        }
        return null;
    }

    /// Resolves `voice` + optional `style` (also accepting `"voice:style"` syntax, `#105`).
    /// Tries `<base>_<style>.vxp` first, gracefully falling back to `<base>.vxp` then `default_voice`.
    fn resolveVoiceWithStyle(self: *Voxtream3Tts, requested: []const u8, style_str: ?[]const u8) Error!ResolvedVoice {
        var base_raw = requested;
        var parsed_style: ?audio.VoiceStyle = if (style_str) |s| audio.VoiceStyle.parse(s) else null;
        if (std.mem.findScalar(u8, requested, ':')) |colon| {
            base_raw = requested[0..colon];
            if (parsed_style == null and colon + 1 < requested.len) {
                parsed_style = audio.VoiceStyle.parse(requested[colon + 1 ..]);
            }
        }
        const base_name = if (base_raw.len == 0 or std.mem.eql(u8, base_raw, "default")) self.default_voice else base_raw;

        if (parsed_style) |st| {
            const st_str = st.asStr();
            var style_buf: [128]u8 = undefined;
            if (base_name.len + 1 + st_str.len <= style_buf.len) {
                @memcpy(style_buf[0..base_name.len], base_name);
                style_buf[base_name.len] = '_';
                @memcpy(style_buf[base_name.len + 1 .. base_name.len + 1 + st_str.len], st_str);
                const styled_name = style_buf[0 .. base_name.len + 1 + st_str.len];
                if (try self.tryLoadVoiceByName(styled_name)) |p| {
                    return .{ .prompt = p, .style = st };
                }
            }
        }
        if (try self.tryLoadVoiceByName(base_name)) |p| {
            return .{ .prompt = p, .style = parsed_style };
        }
        if (self.voices.getPtr(self.default_voice)) |p| {
            return .{ .prompt = p, .style = parsed_style };
        }
        return error.MissingVoicePrompt;
    }

    fn findPrefixSlot(self: *Voxtream3Tts, voice_key: usize, lang_key: u32) ?*PrefixCacheSlot {
        for (&self.prefix_cache) |*s| {
            if (s.voice_ptr == voice_key and s.lang_id == lang_key) return s;
        }
        return null;
    }

    fn findOrAllocPrefixSlot(self: *Voxtream3Tts, voice_key: usize, lang_key: u32) *PrefixCacheSlot {
        self.prefix_lru_tick += 1;
        if (self.findPrefixSlot(voice_key, lang_key)) |s| {
            s.last_use = self.prefix_lru_tick;
            return s;
        }
        var victim_idx: usize = 0;
        var min_use: u64 = std.math.maxInt(u64);
        for (&self.prefix_cache, 0..) |*s, idx| {
            if (s.voice_ptr == 0) {
                victim_idx = idx;
                break;
            }
            if (s.last_use < min_use) {
                min_use = s.last_use;
                victim_idx = idx;
            }
        }
        const slot = &self.prefix_cache[victim_idx];
        slot.freeBuffers(self.gpa);
        slot.voice_ptr = voice_key;
        slot.lang_id = lang_key;
        slot.last_use = self.prefix_lru_tick;
        return slot;
    }

    fn ensureVoicePromptAudioCache(
        self: *Voxtream3Tts,
        gpa: Allocator,
        wl: WorkLayout,
        cpu_host: []const u8,
        prompt: *const phonemizer.VoicePrompt,
        prompt_len: u32,
        slot: *PrefixCacheSlot,
    ) Error!void {
        if (slot.prompt_audio_host != null and slot.prompt_len == prompt_len) {
            return;
        }
        const st = self.stream;
        if (slot.prompt_audio_host) |old| self.gpa.free(old);
        slot.prompt_audio_host = null;
        inline for (.{ &slot.gpu_phone_prefix_v, &slot.gpu_phone_prefix_k, &slot.gpu_prefix_v, &slot.gpu_prefix_k }) |p_slot| {
            if (p_slot.*) |p| {
                cuda.memory.free(p) catch |err| log.warn("voxtream3 free prefix failed: {t}", .{err});
                p_slot.* = null;
            }
        }
        slot.prefix_len = 0;

        // Project speaker embedding (`row 0 = spk_emb_proj(spk)`, `row 1 = 0`).
        @memset(&slot.spk_proj_host, 0.0);
        try cuda.memory.copyHtoDAsync(wl.spk_in, std.mem.sliceAsBytes(prompt.spk_embedding[0..192]), st);
        try launchMatmulBf16(self.fn_matmul_bf16, wl.spk_in, self.gpu_cpu.? + self.cpu_refs.spk_emb_proj, 0, wl.spk_out, 1, d_model, 192, 0, 0, st);
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(slot.spk_proj_host[0..d_model]), wl.spk_out, st);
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

        slot.prompt_audio_host = audio_only;
        slot.prompt_len = prompt_len;
    }

    fn runPhoneFormer(
        self: *Voxtream3Tts,
        wl: WorkLayout,
        slot: *PrefixCacheSlot,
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
            if (slot.gpu_phone_prefix_k) |p| {
                cuda.memory.free(p) catch |err| log.warn("voxtream3 free old phone_prefix_k failed: {t}", .{err});
                slot.gpu_phone_prefix_k = null;
            }
            if (slot.gpu_phone_prefix_v) |p| {
                cuda.memory.free(p) catch |err| log.warn("voxtream3 free old phone_prefix_v failed: {t}", .{err});
                slot.gpu_phone_prefix_v = null;
            }
            const total_p_bytes: u64 = 6 * 2 * @as(u64, save_prefix_len) * 256 * @sizeOf(f32);
            slot.gpu_phone_prefix_k = try cuda.memory.alloc(total_p_bytes);
            slot.gpu_phone_prefix_v = try cuda.memory.alloc(total_p_bytes);
            slot.prefix_len = save_prefix_len;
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
                    try cuda.memory.copyDtoDAsync(slot.gpu_phone_prefix_k.? + dst_off, wl.phone_k + src_off, slice_bytes, st);
                    try cuda.memory.copyDtoDAsync(slot.gpu_phone_prefix_v.? + dst_off, wl.phone_v + src_off, slice_bytes, st);
                }
            }

            if (use_prefix_cache) {
                const pref_bytes: u64 = @as(u64, pos_start) * 256 * @sizeOf(f32);
                const dst_batch_stride: u64 = @as(u64, total_seq_len) * 256 * @sizeOf(f32);
                for (0..2) |b| {
                    const src_off = (@as(u64, li) * 2 + @as(u64, b)) * pref_bytes;
                    const dst_off = @as(u64, b) * dst_batch_stride;
                    try cuda.memory.copyDtoDAsync(kv_k_full + dst_off, slot.gpu_phone_prefix_k.? + src_off, pref_bytes, st);
                    try cuda.memory.copyDtoDAsync(kv_v_full + dst_off, slot.gpu_phone_prefix_v.? + src_off, pref_bytes, st);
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
                    partial.destroy() catch |derr| log.warn("voxtream3 destroy partial temp graph failed: {t}", .{derr});
                    return err;
                };
                const graph = try s.endCapture();
                defer graph.destroy() catch |derr| log.warn("voxtream3 destroy temp graph failed: {t}", .{derr});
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
                        partial.destroy() catch |derr| log.warn("voxtream3 destroy partial dep graph failed: {t}", .{derr});
                        return err;
                    };
                    const graph = try s.endCapture();
                    defer graph.destroy() catch |derr| log.warn("voxtream3 destroy dep graph failed: {t}", .{derr});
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
                    partial.destroy() catch |derr| log.warn("voxtream3 destroy partial mog_mlp graph failed: {t}", .{derr});
                    return err;
                };
                const graph = try s.endCapture();
                defer graph.destroy() catch |derr| log.warn("voxtream3 destroy mog_mlp graph failed: {t}", .{derr});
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
                    partial.destroy() catch |derr| log.warn("voxtream3 destroy partial mog_proj graph failed: {t}", .{derr});
                    return err;
                };
                const graph = try s.endCapture();
                defer graph.destroy() catch |derr| log.warn("voxtream3 destroy mog_proj graph failed: {t}", .{derr});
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

    fn savePrefixKv(self: *Voxtream3Tts, wl: WorkLayout, slot: *PrefixCacheSlot, prefix_len: u32) cuda.Error!void {
        if (slot.gpu_prefix_k) |p| {
            cuda.memory.free(p) catch |err| log.warn("voxtream3 free old prefix_k failed: {t}", .{err});
            slot.gpu_prefix_k = null;
        }
        if (slot.gpu_prefix_v) |p| {
            cuda.memory.free(p) catch |err| log.warn("voxtream3 free old prefix_v failed: {t}", .{err});
            slot.gpu_prefix_v = null;
        }
        const slice_bytes: u64 = @as(u64, prefix_len) * 256 * @sizeOf(f32);
        const total_bytes: u64 = 12 * 2 * slice_bytes;
        const pk = try cuda.memory.alloc(total_bytes);
        errdefer cuda.memory.free(pk) catch |err| log.warn("voxtream3 errdefer free prefix_k failed: {t}", .{err});
        const pv = try cuda.memory.alloc(total_bytes);
        errdefer cuda.memory.free(pv) catch |err| log.warn("voxtream3 errdefer free prefix_v failed: {t}", .{err});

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
        slot.gpu_prefix_k = pk;
        slot.gpu_prefix_v = pv;
        slot.prefix_len = prefix_len;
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
