//! Pure-Zig CUDA + Hybrid GPU/CPU AVX2 inference engine for NemoChonk-Nano-95B-A7B (`#116`).
//!
//! Exploits Mistral Large 5's `shortcut_moe_pos1 = true` architecture to overlap
//! CPU AVX2 cold MXFP4 expert execution (`CpuMxfp4Pool`) with GPU GDP/Sparse-MQA
//! attention, Shared Expert MLP, and GPU Hot-Cache MXFP4 experts simultaneously!

const std = @import("std");
const log = std.log.scoped(.nemochonk);
const dflash = @import("dflash");
const cuda = @import("cuda");
const weights = @import("weights");
const loader_mod = @import("loader.zig");
const pool_mod = @import("cpu_mxfp4_pool.zig");
const cache_mod = @import("expert_cache.zig");
const dsa_mod = @import("dsa_indexer.zig");
const prefill_mod = @import("prefill.zig");
const dflash_hooks = @import("dflash_hooks.zig");
const mtp_mod = @import("mtp.zig");
const kernels_image: [:0]const u8 = @embedFile("nemochonk_kernel_image");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const Checkpoint = loader_mod.Checkpoint;
const CpuMxfp4Pool = pool_mod.CpuMxfp4Pool;
const ColdJob = pool_mod.ColdJob;

/// Configurable CPU/GPU cold-expert execution policy (`.silent`, `.balanced`, `.max`).
pub const ColdPolicy = cache_mod.ColdPolicy;
/// W-TinyLFU expert slab cache + zero-stall async PCIe swapper + ephemeral cold ring.
pub const ExpertCache = cache_mod.ExpertCache;

/// Total logical ML5 decoder blocks (`40`).
pub const num_blocks = loader_mod.num_blocks;
/// Number of Gated DeltaProduct (GDP) linear-attention blocks (`32`).
pub const num_gdp_blocks = loader_mod.num_gdp_blocks;
/// Number of NoPE Sparse MQA blocks (`8`).
pub const num_mqa_blocks = loader_mod.num_mqa_blocks;
/// Number of Shortcut Latent MoE blocks in the backbone (`28`).
pub const num_moe_blocks = loader_mod.num_moe_blocks;
/// Total MoE expert banks (`28` backbone + `1` native MTP-3 layer = `29`).
pub const num_total_moe_slots = loader_mod.num_total_moe_slots;
/// MoE slot index assigned to `mtp_layers.0.experts.*`.
pub const mtp_moe_slot = loader_mod.mtp_moe_slot;
/// Maximum speculative verify batch width (`1` base + up to `7` drafts, `W=1..8`).
pub const max_batch = pool_mod.max_batch_tokens;
/// Maximum active routed expert slots across a `W <= 8` verify batch (`8 * 10 = 80`).
pub const max_batch_experts: usize = max_batch * 10;
/// Aligned byte offset of `d_top_weights` relative to `d_top_ids` for contiguous DtoH (`512 B`).
pub const router_weights_off: usize = (max_batch_experts * 4 + 255) & ~@as(usize, 255);
/// Aligned byte offset of `d_routed_in` relative to `d_top_ids` for contiguous DtoH (`1024 B`).
pub const router_in_off: usize = router_weights_off * 2;
/// Routed MXFP4 experts per MoE block (`512`).
pub const num_experts = loader_mod.num_experts;
/// Model hidden dimension (`3072`).
pub const dim = loader_mod.dim;
/// Tekken v15 vocabulary size (`262144`).
pub const vocab_size = loader_mod.vocab_size;
/// Packed byte size of one complete MXFP4 routed expert (`w1+w1_s+w2+w2_s`).
pub const slab_total_bytes = loader_mod.slab_total_bytes;

const eps: f32 = 1e-5;
const routed_scale: f32 = 3.16;
const cold_sentinel: u16 = 0xffff;

/// Errors returned by `NemoChonkEngine`.
pub const Error = error{
    ContextFull,
    VramLimitExceeded,
    OutOfMemory,
} || cuda.Error || loader_mod.Error;

/// MQA KV cache storage format (`F16`, compact `Q8_0`, or `SealKV RHT256 + Q4_1 + Sink16`).
pub const KvMode = dsa_mod.KvMode;

/// Drafter logit-margin thresholds for adaptive MTP depth (`K in {1, 2, 3}`).
/// Empirically tuned on Prose & Code margin-vs-acceptance histograms:
/// - `margin(d1) < 1.0`: `d1` acceptance drops to ~25% -> stop at `K = 1` (`W = 2`).
/// - `margin(d1) >= 2.0` & `margin(d2) >= 3.0`: `d2` acceptance is 80-100%, `d3` is 63%+ -> extend to `K = 3` (`W = 4`).
pub const AdaptiveMtpConfig = struct {
    /// Stop drafting at `K = 1` (`W = 2`) when `margin(d1) < tau1`.
    tau1: f32 = 1.0,
    /// Require `margin(d1) >= tau2_a` AND `margin(d2) >= tau2_b` to extend to `K = 3` (`W = 4`).
    tau2_a: f32 = 2.0,
    tau2_b: f32 = 3.0,
};

/// Configuration for `NemoChonkEngine.init`.
pub const Config = struct {
    /// Hard VRAM ceiling (`22 GiB` default for Hyprland desktop safety).
    vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes,
    /// Maximum context length for the 8 NoPE MQA + 1 MTP KV caches (`4096`..`1_048_576`).
    max_ctx: u32 = 4096,
    /// Grow KV/DSA caches on demand from `initial_kv_cap` up to `max_ctx` so unused
    /// context VRAM dynamically serves as extra hot MoE slabs at short/medium ctx (`#140`).
    dynamic_kv_pool: bool = true,
    /// Initial committed KV/DSA capacity when `dynamic_kv_pool` is enabled (`16,384` default).
    initial_kv_cap: u32 = 16_384,
    /// Legacy compact `Q8_0` MQA KV toggle (`null` = automatic: `F16` <= 64k, `SealKV-Q4_1` > 64k).
    kv_q8: ?bool = null,
    /// Explicit MQA KV cache mode (`.f16`, `.q8_0`, `.sealkv_q4_1`); overrides `kv_q8` when set.
    kv_mode: ?KvMode = null,
    /// Desired VRAM budget for the dynamic MXFP4 hot-expert slab cache (`0` = all-cold MoE).
    hot_expert_budget_mib: u32 = 15_500,
    /// CPU/GPU cold-expert execution budget (`.silent`, `.balanced`, `.max`).
    cold_policy: ColdPolicy = .max,
    /// Number of persistent CPU AVX2 worker threads (`0` = auto from `cold_policy`).
    cpu_threads: usize = 0,
    /// Spin-wait before futex parking in `CpuMxfp4Pool` (`null` = `true` for `.max`, `false` for `.balanced`/`.silent`).
    cpu_spin_wait: ?bool = null,
    /// Enable dynamic W-TinyLFU hot-cache promotion of cold experts into VRAM slabs.
    enable_promotion: bool = true,
    /// Use non-blocking zero-stall async PCIe swap (`copy_stream` + double-buffered staging) for live promotions.
    async_promotion: bool = true,
    /// Maximum cold experts promoted into VRAM per token (`0` = unlimited).
    max_promote_per_token: u32 = 280,
    /// Protected minimum VRAM slabs pinned for `mtp_layers.0` drafter experts (`0` = unpinned).
    mtp_pin_slabs: u32 = 160,
    /// Skip cold experts inside `mtp_layers.0` when `>= 6` experts are hot (100% lossless; verified by target!).
    drafter_hot_only: bool = false,
    /// Drafter logit-margin thresholds when `decodeMtpLoop(..., depth = 0)` runs adaptive MTP depth.
    adaptive_mtp: AdaptiveMtpConfig = .{},
    /// Skip loading native `mtp_layers.0` + `lm_head_q4` + `mtp_pin_slabs` (`~944+ MiB` VRAM freed for DFlash-2, `#151`).
    disable_native_mtp: bool = false,
    /// Enable post-block `block_readout` tap capture at blocks `[0, 10, 19, 29, 39]` into `taps_dev` (`#151`).
    tap_capture_enabled: bool = false,
    /// Optional external DFlash-2 drafter checkpoint directory (`ServeAdapter` wires `DFlashDrafter` & sets `disable_native_mtp = true`).
    dflash_path: ?[]const u8 = null,
    /// GPU weight format for `dflash_path` (`.q4_0` ~510 MiB default, or `.q8_0` ~850 MiB).
    dflash_weight_format: dflash.WeightFormat = .q4_0,
    /// Optional load-time LoRA adapter path (PEFT dir or GGUF LoRA, `#153`).
    lora_path: ?[]const u8 = null,
    /// User LoRA scale multiplier (`0.0` = identity/no-op, `1.0` = nominal, `#153`).
    lora_scale: f32 = 1.0,
    /// LoRA application mode (`auto`, `loadtime`, or `runtime`, `#153`).
    lora_mode: weights.lora.ApplyMode = .auto,
    /// Optional directory holding quantized `blk.<LL>.g8i8.bin` (+ `blk.mtp.g8i8.bin`) layers (`2.0625 bpw`).
    g8i8_dir: ?[]const u8 = null,
};

/// Per-step telemetry returned by `stepToken`.
pub const StepStats = struct {
    next_token: u32 = 0,
    max_logit: f32 = 0.0,
    hot_experts: u32 = 0,
    cold_experts: u32 = 0,
    promoted: u32 = 0,
    cpu_wait_us: u64 = 0,
};

/// Optional numerical capture buffers for reference parity testing (`tests/nemochonk.zig`).
pub const Capture = struct {
    /// If non-null, captures `[3 * 3072]` streams after block `b` when `block_streams[b] != null`.
    block_streams: [num_blocks]?[]f32 = @splat(null),
    /// If non-null, captures `[3072]` post-readout normalized vector before LM head.
    final_norm: ?[]f32 = null,
    /// If non-null, captures `[262144]` FP32 logits.
    logits: ?[]f32 = null,
    /// Captures routed top-10 expert IDs per MoE block (`moe_slot`).
    router_ids: [num_moe_blocks][10]u32 = @splat(@splat(0)),
    /// Captures routed top-10 weights per MoE block (`moe_slot`).
    router_weights: [num_moe_blocks][10]f32 = @splat(@splat(0.0)),
    /// Optional capture of normalized 768-dim latent MoE input per MoE block (`moe_slot`).
    router_latent: ?*[num_moe_blocks][768]f32 = null,
};

/// Contiguous hot-expert routing table uploaded in ONE `copyHtoDAsync` (`8,672 B`) per MoE layer.
pub const HotBatchMeta = extern struct {
    uniq_slabs: [max_batch_experts]u32,
    uniq_counts: [max_batch_experts]u32,
    uniq_toks: [max_batch_experts * max_batch]u32,
    uniq_out_slots: [max_batch_experts * max_batch]u32,
    uniq_weights: [max_batch_experts * max_batch]f32,
    /// Per-token list of `oslot` indices in canonical `slab_id` ascending order (`[8 * 10] u32`).
    tok_hot_slots: [max_batch * 10]u32,
    /// Per-token count of hot slots (`0..10`, `[8] u32`).
    tok_hot_counts: [max_batch]u32,
};

const Kernels = struct {
    wide_read_norm_q8: cuda.Function,
    wide_write: cuda.Function,
    quantize_q8: cuda.Function,
    gemv_q8: cuda.Function,
    gemv_q4_0: cuda.Function,
    gdp_conv_silu: cuda.Function,
    mqa_attn: cuda.Function,
    router_topk: cuda.Function,
    mxfp4_hot_w1: cuda.Function,
    mxfp4_hot_w2_accum: cuda.Function,
    routed_epilogue_norm_q8: cuda.Function,
    argmax_stage1: cuda.Function,
    argmax_stage2: cuda.Function,
    // Multi-token verify (`W <= 8`) + native MTP-3 + DFlash-2 tap kernels (`#121`, `#151`)
    wide_read_norm_q8_batch: cuda.Function,
    wide_write_batch: cuda.Function,
    wide_write_read_norm_q8_batch: cuda.Function,
    wide_readout_tap_batch: cuda.Function,
    gemv_q8_batch: cuda.Function,
    gemv_q8_batch2: cuda.Function,
    gemv_q8_batch3: cuda.Function,
    gemv_q8_batch4: cuda.Function,
    gemv_q8_k1536: [4]cuda.Function,
    gemv_q8_k768: [4]cuda.Function,
    gemv_q8_fused_gdp: cuda.Function,
    gemv_q8_fused_gdp_batch2: cuda.Function,
    gemv_q8_fused_gdp_batch3: cuda.Function,
    gemv_q8_fused_gdp_batch4: cuda.Function,
    gemv_q8_fused_mqa: cuda.Function,
    gemv_q8_fused_mqa_batch2: cuda.Function,
    gemv_q8_fused_mqa_batch3: cuda.Function,
    gemv_q8_fused_mqa_batch4: cuda.Function,
    gemv_q8_fused_moe_pro: cuda.Function,
    gemv_q8_fused_moe_pro_batch2: cuda.Function,
    gemv_q8_fused_moe_pro_batch3: cuda.Function,
    gemv_q8_fused_moe_pro_batch4: cuda.Function,
    gdp_conv_silu_batch: cuda.Function,
    gdp_delta_fast: cuda.Function,
    gdp_o_norm_q8: cuda.Function,
    gdp_ssm_rollback: cuda.Function,
    gdp_conv_rollback: cuda.Function,
    mqa_write_kv_batch: cuda.Function,
    mqa_attn_batch: cuda.Function,
    router_topk_batch: cuda.Function,
    mxfp4_hot_w1_batch: cuda.Function,
    mxfp4_hot_w2_accum_batch: cuda.Function,
    routed_epilogue_batch: cuda.Function,
    routed_epilogue_split_batch: cuda.Function,
    argmax_stage1_batch: cuda.Function,
    argmax_stage2_batch: cuda.Function,
    topk64_stage1_batch: cuda.Function,
    topk64_stage2_batch: cuda.Function,
    mtp_input_prep: cuda.Function,
    rms_norm_q8_batch: cuda.Function,
    // Batched prefill (`r = 32..2048`, IMMA.16832, `#121`)
    embed_broadcast_prefill: cuda.Function,
    gemm_q8_imma32: cuda.Function,
    gemm_q8_imma64: cuda.Function,
    gdp_conv_silu_prefill: cuda.Function,
    gdp_delta_prefill: cuda.Function,
    mxfp4_hot_w1_prefill: cuda.Function,
    mxfp4_hot_w2_prefill: cuda.Function,
    mxfp4_hot_w1_imma: cuda.Function,
    mxfp4_hot_w2_imma: cuda.Function,
    routed_epilogue_prefill: cuda.Function,
    mqa_attn_prefill: cuda.Function,
    // Native `g8i8` (2.0625 bpw) MoE kernels (`1 LDS.64 + 2 dp4a` + `rht256Warp`)
    rht256_quant_q8: cuda.Function,
    g8i8_hot_w1: cuda.Function,
    g8i8_hot_w2_accum: cuda.Function,
    g8i8_hot_w1_batch: cuda.Function,
    g8i8_hot_w2_accum_batch: cuda.Function,
    g8i8_hot_w2_split_batch: cuda.Function,
    g8i8_hot_w1_prefill: cuda.Function,
    g8i8_hot_w2_prefill: cuda.Function,
};

/// Pure-Zig Hybrid GPU/CPU inference engine for `NemoChonk-Nano-95B-A7B`.
pub const NemoChonkEngine = struct {
    gpa: Allocator,
    io: std.Io,
    cfg: Config,
    ckpt: Checkpoint,
    module: cuda.Module,
    k: Kernels,
    dsa_k: dsa_mod.DsaKernels,
    stream: cuda.Stream,
    sync_ev: cuda.Event,
    router_ev: cuda.Event,
    cpu_pool: *CpuMxfp4Pool,
    kv_mode: KvMode,
    use_kv_q8: bool,
    /// Currently committed GPU KV/DSA capacity (`<= cfg.max_ctx`, grows on demand via `#140`).
    kv_cap: u32,
    /// Highest token count written into KV/DSA since `resetState` (bounded copy length on grow).
    kv_used_len: u32 = 0,
    mqa_kv_layer_stride: usize,
    dsa_state: dsa_mod.DsaState,

    // Recurrent & KV states on GPU (+ speculative rollback snapshots & MTP KV cache)
    gdp_conv_state: DevicePtr, // [32 * 16896 * 3] F32 (~6.2 MiB)
    gdp_ssm_state: DevicePtr, // [32 * 24 * 64 * 128] F32 (24.0 MiB)
    gdp_conv_snap: DevicePtr, // [32 * 4 * 16896 * 3] F32 (~24.7 MiB)
    gdp_ssm_snap: DevicePtr, // [32 * 4 * 24 * 64 * 128] F32 (96.0 MiB)
    mqa_k_cache: DevicePtr, // [8 * max_ctx * 256] F16
    mqa_v_cache: DevicePtr, // [8 * max_ctx * 256] F16
    mtp_k_cache: DevicePtr, // [max_ctx * 256] F16 (~2 MiB @ 4096)
    mtp_v_cache: DevicePtr, // [max_ctx * 256] F16 (~2 MiB @ 4096)

    // Single contiguous scratch buffer for per-token / batched (`W <= 4`) activations (~42 MiB)
    scratch_buf: DevicePtr,
    d_streams: DevicePtr, // [4 * 3 * 3072] F32
    d_x_f32: DevicePtr, // [4 * 3072] F32
    d_x_q8: DevicePtr, // [4 * 12288 / 4] u32
    d_x_sc: DevicePtr, // [4 * 12288 / 32] F32
    d_q_raw: DevicePtr, // [4 * 4096] F32
    d_k_raw: DevicePtr, // [4 * 9216] F32
    d_v_raw: DevicePtr, // [4 * 4608] F32
    d_gate: DevicePtr, // [4 * 1536] F32
    d_decay: DevicePtr, // [4 * 24] F32
    d_beta: DevicePtr, // [4 * 72] F32
    d_qkv_act: DevicePtr, // [4 * 16896] F32
    d_attn_out: DevicePtr, // [4 * 4096] F32
    d_mixer_out: DevicePtr, // [4 * 3072] F32
    d_ffn_h1: DevicePtr, // [4 * 12288] F32
    d_shared_out: DevicePtr, // [4 * 3072] F32
    d_router_logits: DevicePtr, // [4 * 512] F32
    d_top_ids: DevicePtr, // [4 * 10] u32
    d_top_weights: DevicePtr, // [4 * 10] F32
    d_routed_in: DevicePtr, // [4 * 768] F32
    d_routed_in_q8: DevicePtr, // [4 * 192] u32
    d_routed_in_sc: DevicePtr, // [4 * 24] F32
    d_hot_meta: DevicePtr, // `HotBatchMeta` (2240 B contiguous)
    d_hot_slabs: DevicePtr, // [40] u32
    d_hot_counts: DevicePtr, // [40] u32
    d_hot_toks: DevicePtr, // [40 * 4] u32
    d_hot_out_slots: DevicePtr, // [80 * 8] u32
    d_hot_weights: DevicePtr, // [80 * 8] F32
    d_hot_tok_slots: DevicePtr, // [8 * 10] u32
    d_hot_tok_counts: DevicePtr, // [8] u32
    d_hot_w2_part: DevicePtr, // [80 * 768] F32 (240 KiB L2-resident split partials)
    d_cold_meta: DevicePtr, // `HotBatchMeta` (2240 B contiguous) for PCIe-streamed cold experts
    d_cold_slabs: DevicePtr, // [40] u32
    d_cold_counts: DevicePtr, // [40] u32
    d_cold_toks: DevicePtr, // [40 * 4] u32
    d_cold_out_slots: DevicePtr, // [40 * 4] u32
    d_cold_weights: DevicePtr, // [40 * 4] F32
    d_hot_h1: DevicePtr, // [40 * 4096] F32
    d_hot_h1_q8: DevicePtr, // [40 * 1024] u32
    d_hot_h1_sc: DevicePtr, // [40 * 128] F32
    d_gpu_acc: DevicePtr, // [4 * 768] F32
    d_cpu_acc: DevicePtr, // [4 * 768] F32
    d_routed_out: DevicePtr, // [4 * 3072] F32
    d_logits: DevicePtr, // [4 * 262144] F32
    d_am_val: DevicePtr, // [4 * 256] F32
    d_am_idx: DevicePtr, // [4 * 256] u32
    d_am_val2: DevicePtr, // [4 * 256] F32 (exact 2nd-best per CTA for margin)
    d_best_id: DevicePtr, // [4] u32 (contiguous with d_best_val & d_best_margin!)
    d_best_val: DevicePtr, // [4] F32
    d_best_margin: DevicePtr, // [4] F32
    d_topk_part_val: DevicePtr, // [4 * 64 * 64] F32
    d_topk_part_idx: DevicePtr, // [4 * 64 * 64] u32
    d_topk_out_ids: DevicePtr, // [4 * 64] u32 (contiguous with d_topk_out_vals!)
    d_topk_out_vals: DevicePtr, // [4 * 64] F32
    // MTP-3 & DFlash-2 working buffers
    d_target_h: DevicePtr, // [8 * 3072] F32 saved target final_norm hidden states
    d_mtp_emb: DevicePtr, // [8 * 3072] F32
    d_mtp_res: DevicePtr, // [8 * 3072] F32
    d_mtp_h_out: DevicePtr, // [8 * 3072] F32
    /// Reusable GPU tap buffer `[5, max_batch, dim]` FP32 (`480 KiB`) for DFlash-2 blocks `[0, 10, 19, 29, 39]`.
    taps_dev: DevicePtr,
    /// When `true`, `stepEmbed` / `stepBatch` captures post-block `block_readout` taps into `taps_dev`.
    tap_capture_enabled: bool = false,

    // Contiguous pinned host buffer for zero-overhead batched router/routed_in/cpu_acc/hot DMA (`1 MiB`)
    host_xfer: cuda.memory.HostBuffer,

    // W-TinyLFU Hot-Expert Slab Cache + Zero-Stall Async PCIe Swap + Ephemeral Cold Ring (`#122`)
    cache: ExpertCache,
    slab_pool: DevicePtr,
    num_slabs: u32,
    next_free_slab: u32 = 0,

    // Cumulative telemetry
    total_hot: u64 = 0,
    total_cold: u64 = 0,
    // Lazily allocated reusable batched prefill workspace (freed in `deinit`)
    prefill_ws: ?*prefill_mod.PrefillWorkspace = null,

    /// Loads checkpoint, compiles/loads NVPTX kernels, allocates states & hot-expert slab cache.
    pub fn init(gpa: Allocator, io: std.Io, model_dir: []const u8, cfg: Config) Error!NemoChonkEngine {
        var ckpt = try Checkpoint.loadWithOptions(gpa, io, model_dir, cfg.vram_ceiling_bytes, .{
            .load_mtp = !cfg.disable_native_mtp,
            .lora_path = cfg.lora_path,
            .lora_scale = cfg.lora_scale,
            .lora_mode = cfg.lora_mode,
            .g8i8_dir = cfg.g8i8_dir,
        });
        errdefer ckpt.deinit();

        var jit: cuda.Jit = .{};
        var module = try cuda.Module.loadPtx(kernels_image, &jit);
        errdefer module.unload() catch |err| log.warn("nemochonk module unload failed: {t}", .{err});

        const k = Kernels{
            .wide_read_norm_q8 = try module.function("wideReadNormQ8Kernel"),
            .wide_write = try module.function("wideWriteKernel"),
            .quantize_q8 = try module.function("quantizeQ8Kernel"),
            .gemv_q8 = try module.function("gemvQ8Kernel"),
            .gemv_q4_0 = try module.function("gemvQ4Kernel"),
            .gdp_conv_silu = try module.function("gdpConvSiluKernel"),
            .mqa_attn = try module.function("mqaAttnKernel"),
            .router_topk = try module.function("routerTopkKernel"),
            .mxfp4_hot_w1 = try module.function("mxfp4HotW1Kernel"),
            .mxfp4_hot_w2_accum = try module.function("mxfp4HotW2AccumKernel"),
            .routed_epilogue_norm_q8 = try module.function("routedEpilogueNormQ8Kernel"),
            .argmax_stage1 = try module.function("argmaxStage1Kernel"),
            .argmax_stage2 = try module.function("argmaxStage2Kernel"),
            .wide_read_norm_q8_batch = try module.function("wideReadNormQ8BatchKernel"),
            .wide_write_batch = try module.function("wideWriteBatchKernel"),
            .wide_write_read_norm_q8_batch = try module.function("wideWriteReadNormQ8BatchKernel"),
            .wide_readout_tap_batch = try module.function("wideReadoutTapBatchKernel"),
            .gemv_q8_batch = try module.function("gemvQ8BatchKernel"),
            .gemv_q8_batch2 = try module.function("gemvQ8Batch2Kernel"),
            .gemv_q8_batch3 = try module.function("gemvQ8Batch3Kernel"),
            .gemv_q8_batch4 = try module.function("gemvQ8Batch4Kernel"),
            .gemv_q8_k1536 = .{
                try module.function("gemvQ8K1536W1Kernel"),
                try module.function("gemvQ8K1536W2Kernel"),
                try module.function("gemvQ8K1536W3Kernel"),
                try module.function("gemvQ8K1536W4Kernel"),
            },
            .gemv_q8_k768 = .{
                try module.function("gemvQ8K768W1Kernel"),
                try module.function("gemvQ8K768W2Kernel"),
                try module.function("gemvQ8K768W3Kernel"),
                try module.function("gemvQ8K768W4Kernel"),
            },
            .gemv_q8_fused_gdp = try module.function("gemvQ8FusedGdpKernel"),
            .gemv_q8_fused_gdp_batch2 = try module.function("gemvQ8FusedGdpBatch2Kernel"),
            .gemv_q8_fused_gdp_batch3 = try module.function("gemvQ8FusedGdpBatch3Kernel"),
            .gemv_q8_fused_gdp_batch4 = try module.function("gemvQ8FusedGdpBatch4Kernel"),
            .gemv_q8_fused_mqa = try module.function("gemvQ8FusedMqaKernel"),
            .gemv_q8_fused_mqa_batch2 = try module.function("gemvQ8FusedMqaBatch2Kernel"),
            .gemv_q8_fused_mqa_batch3 = try module.function("gemvQ8FusedMqaBatch3Kernel"),
            .gemv_q8_fused_mqa_batch4 = try module.function("gemvQ8FusedMqaBatch4Kernel"),
            .gemv_q8_fused_moe_pro = try module.function("gemvQ8FusedMoeProKernel"),
            .gemv_q8_fused_moe_pro_batch2 = try module.function("gemvQ8FusedMoeProBatch2Kernel"),
            .gemv_q8_fused_moe_pro_batch3 = try module.function("gemvQ8FusedMoeProBatch3Kernel"),
            .gemv_q8_fused_moe_pro_batch4 = try module.function("gemvQ8FusedMoeProBatch4Kernel"),
            .gdp_conv_silu_batch = try module.function("gdpConvSiluBatchKernel"),
            .gdp_delta_fast = try module.function("gdpDeltaFastKernel"),
            .gdp_o_norm_q8 = try module.function("gdpONormQ8Kernel"),
            .gdp_ssm_rollback = try module.function("gdpSsmRollbackKernel"),
            .gdp_conv_rollback = try module.function("gdpConvRollbackKernel"),
            .mqa_write_kv_batch = try module.function("mqaWriteKvBatchKernel"),
            .mqa_attn_batch = try module.function("mqaAttnBatchKernel"),
            .router_topk_batch = try module.function("routerTopkBatchKernel"),
            .mxfp4_hot_w1_batch = try module.function("mxfp4HotW1BatchKernel"),
            .mxfp4_hot_w2_accum_batch = try module.function("mxfp4HotW2AccumBatchKernel"),
            .routed_epilogue_batch = try module.function("routedEpilogueBatchKernel"),
            .routed_epilogue_split_batch = try module.function("routedEpilogueSplitBatchKernel"),
            .argmax_stage1_batch = try module.function("argmaxStage1BatchKernel"),
            .argmax_stage2_batch = try module.function("argmaxStage2BatchKernel"),
            .topk64_stage1_batch = try module.function("topk64Stage1BatchKernel"),
            .topk64_stage2_batch = try module.function("topk64Stage2BatchKernel"),
            .mtp_input_prep = try module.function("mtpInputPrepKernel"),
            .rms_norm_q8_batch = try module.function("rmsNormQ8BatchKernel"),
            .embed_broadcast_prefill = try module.function("embedBroadcastPrefillKernel"),
            .gemm_q8_imma32 = try module.function("gemmQ8Imma32Kernel"),
            .gemm_q8_imma64 = try module.function("gemmQ8Imma64Kernel"),
            .gdp_conv_silu_prefill = try module.function("gdpConvSiluPrefillKernel"),
            .gdp_delta_prefill = try module.function("gdpDeltaPrefillKernel"),
            .mxfp4_hot_w1_prefill = try module.function("mxfp4HotW1PrefillKernel"),
            .mxfp4_hot_w2_prefill = try module.function("mxfp4HotW2PrefillKernel"),
            .mxfp4_hot_w1_imma = try module.function("mxfp4HotW1ImmaKernel"),
            .mxfp4_hot_w2_imma = try module.function("mxfp4HotW2ImmaKernel"),
            .routed_epilogue_prefill = try module.function("routedEpiloguePrefillKernel"),
            .mqa_attn_prefill = try module.function("mqaAttnPrefillKernel"),
            .rht256_quant_q8 = try module.function("rht256QuantQ8Kernel"),
            .g8i8_hot_w1 = try module.function("g8i8HotW1Kernel"),
            .g8i8_hot_w2_accum = try module.function("g8i8HotW2AccumKernel"),
            .g8i8_hot_w1_batch = try module.function("g8i8HotW1BatchKernel"),
            .g8i8_hot_w2_accum_batch = try module.function("g8i8HotW2AccumBatchKernel"),
            .g8i8_hot_w2_split_batch = try module.function("g8i8HotW2SplitBatchKernel"),
            .g8i8_hot_w1_prefill = try module.function("g8i8HotW1PrefillKernel"),
            .g8i8_hot_w2_prefill = try module.function("g8i8HotW2PrefillKernel"),
        };
        const dsa_k = try dsa_mod.DsaKernels.load(&module);

        var stream = try cuda.Stream.create(.{ .non_blocking = true });
        errdefer stream.destroy() catch |err| log.warn("nemochonk stream destroy failed: {t}", .{err});
        const sync_ev = try cuda.Event.create(.{ .disable_timing = true });
        errdefer sync_ev.destroy() catch |err| log.warn("nemochonk sync_ev destroy failed: {t}", .{err});
        const router_ev = try cuda.Event.create(.{ .disable_timing = true });
        errdefer router_ev.destroy() catch |err| log.warn("nemochonk router_ev destroy failed: {t}", .{err});

        // Allocate recurrent + KV states (F16, compact Q8_0, or SealKV Q4_1) + DSA indexer K cache.
        // KV format is locked to `cfg.max_ctx` so growing `kv_cap` (`#140`) never changes quant format!
        const kv_mode: KvMode = cfg.kv_mode orelse if (cfg.kv_q8) |q8|
            (if (q8) KvMode.q8_0 else KvMode.f16)
        else if (cfg.max_ctx > dsa_mod.auto_kv_q8_threshold)
            KvMode.sealkv_q4_1
        else
            KvMode.f16;
        const use_kv_q8 = (kv_mode == .q8_0);
        const init_kv_cap: u32 = if (cfg.dynamic_kv_pool and cfg.max_ctx > cfg.initial_kv_cap)
            @max(@as(u32, 4096), cfg.initial_kv_cap)
        else
            cfg.max_ctx;
        const kv_row_bytes: usize = dsa_mod.kvRowBytes(kv_mode);
        const mqa_kv_layer_stride: usize = @as(usize, init_kv_cap) * kv_row_bytes;
        const gdp_conv_bytes: usize = num_gdp_blocks * 16896 * 3 * 4;
        const gdp_ssm_bytes: usize = num_gdp_blocks * 24 * 64 * 128 * 4;
        const mqa_kv_bytes: usize = num_mqa_blocks * mqa_kv_layer_stride;
        const mtp_kv_bytes: usize = if (cfg.disable_native_mtp) 0 else mqa_kv_layer_stride;
        const dsa_total_bytes: usize = dsa_mod.totalStateBytes(init_kv_cap);

        // Enforce strict VRAM safety BEFORE allocating KV + DSA caches!
        {
            const pre_mem = try cuda.memInfo();
            const pre_used = pre_mem.total - pre_mem.free;
            const fixed_need: u64 = @intCast(
                (gdp_conv_bytes + gdp_ssm_bytes) * (1 + max_batch) +
                    2 * mqa_kv_bytes + 2 * mtp_kv_bytes + dsa_total_bytes + 64 * 1024 * 1024,
            );
            if (pre_used + fixed_need > cfg.vram_ceiling_bytes) return error.VramLimitExceeded;
        }

        const gdp_conv_state = try cuda.memory.alloc(gdp_conv_bytes);
        errdefer cuda.memory.free(gdp_conv_state) catch |err| log.warn("nemochonk gdp_conv free failed: {t}", .{err});
        const gdp_ssm_state = try cuda.memory.alloc(gdp_ssm_bytes);
        errdefer cuda.memory.free(gdp_ssm_state) catch |err| log.warn("nemochonk gdp_ssm free failed: {t}", .{err});
        const gdp_conv_snap = try cuda.memory.alloc(gdp_conv_bytes * max_batch);
        errdefer cuda.memory.free(gdp_conv_snap) catch |err| log.warn("nemochonk gdp_conv_snap free failed: {t}", .{err});
        const gdp_ssm_snap = try cuda.memory.alloc(gdp_ssm_bytes * max_batch);
        errdefer cuda.memory.free(gdp_ssm_snap) catch |err| log.warn("nemochonk gdp_ssm_snap free failed: {t}", .{err});
        const mqa_k_cache = try cuda.memory.alloc(mqa_kv_bytes);
        errdefer cuda.memory.free(mqa_k_cache) catch |err| log.warn("nemochonk mqa_k free failed: {t}", .{err});
        const mqa_v_cache = try cuda.memory.alloc(mqa_kv_bytes);
        errdefer cuda.memory.free(mqa_v_cache) catch |err| log.warn("nemochonk mqa_v free failed: {t}", .{err});
        const mtp_k_cache: DevicePtr = if (mtp_kv_bytes > 0) try cuda.memory.alloc(mtp_kv_bytes) else 0;
        errdefer if (mtp_k_cache != 0) cuda.memory.free(mtp_k_cache) catch |err| log.warn("nemochonk mtp_k free failed: {t}", .{err});
        const mtp_v_cache: DevicePtr = if (mtp_kv_bytes > 0) try cuda.memory.alloc(mtp_kv_bytes) else 0;
        errdefer if (mtp_v_cache != 0) cuda.memory.free(mtp_v_cache) catch |err| log.warn("nemochonk mtp_v free failed: {t}", .{err});
        var dsa_state = try dsa_mod.DsaState.init(init_kv_cap);
        errdefer dsa_state.deinit();

        // Plan contiguous scratch buffer sized for `W <= 8` batched verify + MTP-3 / DFlash-2
        var off: usize = 0;
        const alloc_off = struct {
            fn f(cur: *usize, bytes: usize) usize {
                const start = cur.*;
                cur.* = (start + bytes + 255) & ~@as(usize, 255);
                return start;
            }
        }.f;

        const o_streams = alloc_off(&off, max_batch * 3 * dim * 4);
        const o_x_f32 = alloc_off(&off, max_batch * dim * 4);
        const o_x_q8 = alloc_off(&off, max_batch * 12288);
        const o_x_sc = alloc_off(&off, max_batch * (12288 / 32) * 4);
        const o_q_raw = alloc_off(&off, max_batch * 4096 * 4);
        const o_k_raw = alloc_off(&off, max_batch * 9216 * 4);
        const o_v_raw = alloc_off(&off, max_batch * 4608 * 4);
        const o_gate = alloc_off(&off, max_batch * 1536 * 4);
        const o_decay = alloc_off(&off, max_batch * 24 * 4);
        const o_beta = alloc_off(&off, max_batch * 72 * 4);
        const o_qkv_act = alloc_off(&off, max_batch * 16896 * 4);
        const o_attn_out = alloc_off(&off, max_batch * 4096 * 4);
        const o_mixer_out = alloc_off(&off, max_batch * dim * 4);
        const o_ffn_h1 = alloc_off(&off, max_batch * 12288 * 4);
        const o_shared_out = alloc_off(&off, max_batch * dim * 4);
        const o_router_logits = alloc_off(&off, max_batch * 512 * 4);
        const o_top_ids = alloc_off(&off, max_batch * 10 * 4);
        const o_top_weights = alloc_off(&off, max_batch * 10 * 4);
        const o_routed_in = alloc_off(&off, max_batch * 768 * 4);
        std.debug.assert(o_top_weights == o_top_ids + router_weights_off and o_routed_in == o_top_ids + router_in_off);
        const o_routed_in_q8 = alloc_off(&off, max_batch * 768);
        const o_routed_in_sc = alloc_off(&off, max_batch * 24 * 4);
        const o_hot_meta = alloc_off(&off, @sizeOf(HotBatchMeta));
        const o_cold_meta = alloc_off(&off, @sizeOf(HotBatchMeta));
        const o_hot_h1 = alloc_off(&off, max_batch_experts * 4096 * 4);
        const o_hot_h1_q8 = alloc_off(&off, max_batch_experts * 4096);
        const o_hot_h1_sc = alloc_off(&off, max_batch_experts * 128 * 4);
        const o_hot_w2_part = alloc_off(&off, max_batch_experts * 768 * 4);
        const o_gpu_acc = alloc_off(&off, max_batch * 768 * 4);
        const o_cpu_acc = alloc_off(&off, max_batch * 768 * 4);
        const o_routed_out = alloc_off(&off, max_batch * dim * 4);
        const o_logits = alloc_off(&off, max_batch * vocab_size * 4);
        const o_am_val = alloc_off(&off, max_batch * 256 * 4);
        const o_am_idx = alloc_off(&off, max_batch * 256 * 4);
        const o_am_val2 = alloc_off(&off, max_batch * 256 * 4);
        const o_best_pack = alloc_off(&off, max_batch * 12); // contiguous [id, val, margin]
        const o_topk_part_val = alloc_off(&off, max_batch * 64 * 64 * 4);
        const o_topk_part_idx = alloc_off(&off, max_batch * 64 * 64 * 4);
        const o_topk_out_pack = alloc_off(&off, max_batch * 64 * 8); // contiguous [ids, vals]
        const o_target_h = alloc_off(&off, max_batch * dim * 4);
        const o_mtp_emb = alloc_off(&off, max_batch * dim * 4);
        const o_mtp_res = alloc_off(&off, max_batch * dim * 4);
        const o_mtp_h_out = alloc_off(&off, max_batch * dim * 4);
        const o_taps = alloc_off(&off, dflash_hooks.total_tap_bytes);

        const scratch_buf = try cuda.memory.alloc(off);
        errdefer cuda.memory.free(scratch_buf) catch |err| log.warn("nemochonk scratch free failed: {t}", .{err});

        // Auto-size W-TinyLFU hot-expert VRAM slab cache + ephemeral PCIe cold ring under `vram_ceiling_bytes`
        const eff_mtp_pin: u32 = if (cfg.disable_native_mtp) 0 else cfg.mtp_pin_slabs;
        var cache = try ExpertCache.initFormat(gpa, cfg.hot_expert_budget_mib, cfg.vram_ceiling_bytes, eff_mtp_pin, ckpt.is_g8i8);
        errdefer cache.deinit();

        const host_xfer = try cuda.memory.allocHost(1024 * 1024);
        errdefer cuda.memory.freeHost(host_xfer) catch |err| log.warn("nemochonk host_xfer free failed: {t}", .{err});

        const n_workers = cache_mod.resolveWorkerCount(cfg.cold_policy, cfg.cpu_threads);
        const spin_wait = cache_mod.resolveSpinWait(cfg.cold_policy, cfg.cpu_spin_wait);
        if (cfg.cold_policy == .silent) {
            _ = std.os.linux.prctl(29, 1_000, 0, 0, 0);
        }
        const cpu_pool = CpuMxfp4Pool.initWithOptions(gpa, io, n_workers, spin_wait) catch return error.OutOfMemory;
        errdefer cpu_pool.deinit();
        if (ckpt.is_g8i8) try cpu_pool.setG8i8Mode(true);

        const num_slabs = cache.policy.num_cache_slabs;
        const slab_pool = cache.slab_pool;

        var eng = NemoChonkEngine{
            .gpa = gpa,
            .io = io,
            .cfg = cfg,
            .ckpt = ckpt,
            .module = module,
            .k = k,
            .dsa_k = dsa_k,
            .stream = stream,
            .sync_ev = sync_ev,
            .router_ev = router_ev,
            .cpu_pool = cpu_pool,
            .kv_mode = kv_mode,
            .use_kv_q8 = use_kv_q8,
            .kv_cap = init_kv_cap,
            .mqa_kv_layer_stride = mqa_kv_layer_stride,
            .dsa_state = dsa_state,
            .gdp_conv_state = gdp_conv_state,
            .gdp_ssm_state = gdp_ssm_state,
            .gdp_conv_snap = gdp_conv_snap,
            .gdp_ssm_snap = gdp_ssm_snap,
            .mqa_k_cache = mqa_k_cache,
            .mqa_v_cache = mqa_v_cache,
            .mtp_k_cache = mtp_k_cache,
            .mtp_v_cache = mtp_v_cache,
            .scratch_buf = scratch_buf,
            .d_streams = scratch_buf + o_streams,
            .d_x_f32 = scratch_buf + o_x_f32,
            .d_x_q8 = scratch_buf + o_x_q8,
            .d_x_sc = scratch_buf + o_x_sc,
            .d_q_raw = scratch_buf + o_q_raw,
            .d_k_raw = scratch_buf + o_k_raw,
            .d_v_raw = scratch_buf + o_v_raw,
            .d_gate = scratch_buf + o_gate,
            .d_decay = scratch_buf + o_decay,
            .d_beta = scratch_buf + o_beta,
            .d_qkv_act = scratch_buf + o_qkv_act,
            .d_attn_out = scratch_buf + o_attn_out,
            .d_mixer_out = scratch_buf + o_mixer_out,
            .d_ffn_h1 = scratch_buf + o_ffn_h1,
            .d_shared_out = scratch_buf + o_shared_out,
            .d_router_logits = scratch_buf + o_router_logits,
            .d_top_ids = scratch_buf + o_top_ids,
            .d_top_weights = scratch_buf + o_top_weights,
            .d_routed_in = scratch_buf + o_routed_in,
            .d_routed_in_q8 = scratch_buf + o_routed_in_q8,
            .d_routed_in_sc = scratch_buf + o_routed_in_sc,
            .d_hot_meta = scratch_buf + o_hot_meta,
            .d_hot_slabs = scratch_buf + o_hot_meta + @offsetOf(HotBatchMeta, "uniq_slabs"),
            .d_hot_counts = scratch_buf + o_hot_meta + @offsetOf(HotBatchMeta, "uniq_counts"),
            .d_hot_toks = scratch_buf + o_hot_meta + @offsetOf(HotBatchMeta, "uniq_toks"),
            .d_hot_out_slots = scratch_buf + o_hot_meta + @offsetOf(HotBatchMeta, "uniq_out_slots"),
            .d_hot_weights = scratch_buf + o_hot_meta + @offsetOf(HotBatchMeta, "uniq_weights"),
            .d_hot_tok_slots = scratch_buf + o_hot_meta + @offsetOf(HotBatchMeta, "tok_hot_slots"),
            .d_hot_tok_counts = scratch_buf + o_hot_meta + @offsetOf(HotBatchMeta, "tok_hot_counts"),
            .d_hot_w2_part = scratch_buf + o_hot_w2_part,
            .d_cold_meta = scratch_buf + o_cold_meta,
            .d_cold_slabs = scratch_buf + o_cold_meta + @offsetOf(HotBatchMeta, "uniq_slabs"),
            .d_cold_counts = scratch_buf + o_cold_meta + @offsetOf(HotBatchMeta, "uniq_counts"),
            .d_cold_toks = scratch_buf + o_cold_meta + @offsetOf(HotBatchMeta, "uniq_toks"),
            .d_cold_out_slots = scratch_buf + o_cold_meta + @offsetOf(HotBatchMeta, "uniq_out_slots"),
            .d_cold_weights = scratch_buf + o_cold_meta + @offsetOf(HotBatchMeta, "uniq_weights"),
            .d_hot_h1 = scratch_buf + o_hot_h1,
            .d_hot_h1_q8 = scratch_buf + o_hot_h1_q8,
            .d_hot_h1_sc = scratch_buf + o_hot_h1_sc,
            .d_gpu_acc = scratch_buf + o_gpu_acc,
            .d_cpu_acc = scratch_buf + o_cpu_acc,
            .d_routed_out = scratch_buf + o_routed_out,
            .d_logits = scratch_buf + o_logits,
            .d_am_val = scratch_buf + o_am_val,
            .d_am_idx = scratch_buf + o_am_idx,
            .d_am_val2 = scratch_buf + o_am_val2,
            .d_best_id = scratch_buf + o_best_pack,
            .d_best_val = scratch_buf + o_best_pack + max_batch * 4,
            .d_best_margin = scratch_buf + o_best_pack + max_batch * 8,
            .d_topk_part_val = scratch_buf + o_topk_part_val,
            .d_topk_part_idx = scratch_buf + o_topk_part_idx,
            .d_topk_out_ids = scratch_buf + o_topk_out_pack,
            .d_topk_out_vals = scratch_buf + o_topk_out_pack + max_batch * 64 * 4,
            .d_target_h = scratch_buf + o_target_h,
            .d_mtp_emb = scratch_buf + o_mtp_emb,
            .d_mtp_res = scratch_buf + o_mtp_res,
            .d_mtp_h_out = scratch_buf + o_mtp_h_out,
            .taps_dev = scratch_buf + o_taps,
            .tap_capture_enabled = cfg.tap_capture_enabled,
            .cache = cache,
            .slab_pool = slab_pool,
            .num_slabs = num_slabs,
            .host_xfer = host_xfer,
        };
        try eng.resetState();

        const final_mem = try cuda.memInfo();
        const final_used_mib = (final_mem.total - final_mem.free) / (1024 * 1024);
        log.info(
            "NemoChonk ready ({s}): dense={d} MiB, max_ctx={d} (kv_cap={d}, {s} KV + int8 DSA={d} MiB), hot_slabs={d} (mtp_pin={d}, ring={d}, {d} MiB), policy={t} (cpu_workers={d}, spin={}), total_vram={d} MiB",
            .{
                if (ckpt.is_g8i8) "g8i8" else "mxfp4",
                (ckpt.gpu_q8_bytes + ckpt.gpu_f32_bytes) / (1024 * 1024),
                cfg.max_ctx,
                init_kv_cap,
                dsa_mod.kvModeName(kv_mode),
                (2 * mqa_kv_bytes + 2 * mtp_kv_bytes + dsa_total_bytes) / (1024 * 1024),
                num_slabs,
                eng.cache.policy.mtp_pin_slabs,
                eng.cache.policy.num_ring,
                (@as(u64, eng.cache.policy.total_slabs) * ckpt.expertSlabBytes()) / (1024 * 1024),
                cfg.cold_policy,
                cpu_pool.n_workers,
                spin_wait,
                final_used_mib,
            },
        );
        return eng;
    }

    /// Releases all GPU buffers, worker threads, and mmap'd checkpoint shards.
    pub fn deinit(self: *NemoChonkEngine) void {
        if (self.prefill_ws) |ws| {
            ws.deinit(self.gpa);
            self.prefill_ws = null;
        }
        self.cpu_pool.deinit();
        cuda.memory.freeHost(self.host_xfer) catch |err| log.warn("nemochonk host_xfer free failed: {t}", .{err});
        self.cache.deinit();
        cuda.memory.free(self.scratch_buf) catch |err| log.warn("nemochonk scratch free failed: {t}", .{err});
        self.dsa_state.deinit();
        if (self.mtp_v_cache != 0) cuda.memory.free(self.mtp_v_cache) catch |err| log.warn("nemochonk mtp_v free failed: {t}", .{err});
        if (self.mtp_k_cache != 0) cuda.memory.free(self.mtp_k_cache) catch |err| log.warn("nemochonk mtp_k free failed: {t}", .{err});
        cuda.memory.free(self.mqa_v_cache) catch |err| log.warn("nemochonk mqa_v free failed: {t}", .{err});
        cuda.memory.free(self.mqa_k_cache) catch |err| log.warn("nemochonk mqa_k free failed: {t}", .{err});
        cuda.memory.free(self.gdp_ssm_snap) catch |err| log.warn("nemochonk gdp_ssm_snap free failed: {t}", .{err});
        cuda.memory.free(self.gdp_conv_snap) catch |err| log.warn("nemochonk gdp_conv_snap free failed: {t}", .{err});
        cuda.memory.free(self.gdp_ssm_state) catch |err| log.warn("nemochonk gdp_ssm free failed: {t}", .{err});
        cuda.memory.free(self.gdp_conv_state) catch |err| log.warn("nemochonk gdp_conv free failed: {t}", .{err});
        self.router_ev.destroy() catch |err| log.warn("nemochonk router_ev destroy failed: {t}", .{err});
        self.sync_ev.destroy() catch |err| log.warn("nemochonk sync_ev destroy failed: {t}", .{err});
        self.stream.destroy() catch |err| log.warn("nemochonk stream destroy failed: {t}", .{err});
        self.module.unload() catch |err| log.warn("nemochonk module unload failed: {t}", .{err});
        self.ckpt.deinit();
        self.* = undefined;
    }

    /// Synchronizes `ev` without blocking `self.stream`'s subsequent work: uses
    /// low-latency 15 us `nanosleep` polling in `.silent` mode, `ev.synchronize()` otherwise (`#137`).
    pub fn syncEvent(self: *const NemoChonkEngine, ev: cuda.Event) cuda.Error!void {
        if (self.cfg.cold_policy == .silent) {
            while (!(try ev.query())) {
                var ts = std.os.linux.timespec{ .sec = 0, .nsec = 15_000 };
                _ = std.os.linux.nanosleep(&ts, null);
            }
        } else {
            try ev.synchronize();
        }
    }

    /// Synchronizes `self.stream`: uses a low-latency 15 us `nanosleep` poll
    /// (with 1 us Linux hrtimer slack) in `.silent` mode so host CPU stays low
    /// without `CU_EVENT_BLOCKING_SYNC`'s ~180 us IRQ wakeup penalty.
    pub fn syncStream(self: *const NemoChonkEngine) cuda.Error!void {
        if (self.cfg.cold_policy == .silent) {
            try self.sync_ev.record(self.stream);
            try self.syncEvent(self.sync_ev);
        } else {
            try self.stream.synchronize();
        }
    }

    /// Dynamically grows GPU KV + DSA caches when sequence length exceeds `self.kv_cap`,
    /// reclaiming only the needed slabs from `ExpertCache` under `vram_ceiling_bytes` (`#140`).
    /// Fast path (`needed_ctx <= self.kv_cap`) is a single integer branch (`0` overhead).
    pub fn ensureKvCapacity(self: *NemoChonkEngine, needed_ctx: u32) Error!void {
        if (needed_ctx <= self.kv_cap) return;
        if (needed_ctx > self.cfg.max_ctx) return error.ContextFull;

        var new_cap: u32 = @max(self.kv_cap, 4096);
        while (new_cap < needed_ctx and new_cap < self.cfg.max_ctx) {
            const doubled = @as(u64, new_cap) * 2;
            new_cap = if (doubled >= self.cfg.max_ctx) self.cfg.max_ctx else @intCast(doubled);
        }
        try self.resizeKvCapacity(new_cap, self.kv_used_len);
    }

    /// Shrinks KV/DSA caches back to `initial_kv_cap` (call after `resetState` when
    /// ending a long context) so freed VRAM immediately returns to hot MoE slabs (`#140`).
    pub fn reclaimKvToInitial(self: *NemoChonkEngine) Error!void {
        if (!self.cfg.dynamic_kv_pool) return;
        const target = @min(self.cfg.max_ctx, @max(@as(u32, 4096), self.cfg.initial_kv_cap));
        if (self.kv_cap <= target) return;
        try self.resizeKvCapacity(target, 0);
    }

    fn resizeKvCapacity(self: *NemoChonkEngine, new_cap: u32, copy_len: u32) Error!void {
        if (new_cap == self.kv_cap) return;
        const old_cap = self.kv_cap;
        const old_slabs = self.num_slabs;
        const kv_row_bytes: usize = dsa_mod.kvRowBytes(self.kv_mode);
        const new_stride: usize = @as(usize, new_cap) * kv_row_bytes;
        const new_mqa_bytes: usize = num_mqa_blocks * new_stride;
        const new_mtp_bytes: usize = if (self.cfg.disable_native_mtp) 0 else new_stride;
        const eff_mtp_pin: u32 = if (self.cfg.disable_native_mtp) 0 else self.cfg.mtp_pin_slabs;
        const new_dsa_bytes: usize = dsa_mod.totalStateBytes(new_cap);
        const new_total_bytes: u64 = @intCast(2 * new_mqa_bytes + 2 * new_mtp_bytes + new_dsa_bytes);

        try self.stream.synchronize();
        try self.cache.drainAsync();
        if (self.prefill_ws) |ws| {
            ws.deinit(self.gpa);
            self.prefill_ws = null;
        }

        // Ensure peak VRAM during `old -> new` DtoD copy stays strictly `<= vram_ceiling_bytes`!
        // Only touch `self.cache` when headroom is insufficient (or when reclaiming on shrink),
        // so growing `16k -> 32k -> 64k` inside existing headroom preserves 100% of warm MoE slabs (`#140`)!
        const mem0 = try cuda.memInfo();
        const used0 = mem0.total - mem0.free;
        const safety: u64 = 64 * 1024 * 1024;
        var did_shrink_cache = false;
        if (used0 + new_total_bytes + safety > self.cfg.vram_ceiling_bytes) {
            _ = try self.cache.resizeHotSlabs(0, self.cfg.vram_ceiling_bytes, eff_mtp_pin, self.stream);
            self.slab_pool = self.cache.slab_pool;
            self.num_slabs = self.cache.policy.num_cache_slabs;
            self.syncSlabTelemetry();
            did_shrink_cache = true;
        }

        const mem1 = try cuda.memInfo();
        const used1 = mem1.total - mem1.free;
        if (used1 + new_total_bytes > self.cfg.vram_ceiling_bytes) return error.VramLimitExceeded;

        const new_mqa_k = try cuda.memory.alloc(new_mqa_bytes);
        errdefer cuda.memory.free(new_mqa_k) catch |err| log.warn("nemochonk new_mqa_k free failed: {t}", .{err});
        const new_mqa_v = try cuda.memory.alloc(new_mqa_bytes);
        errdefer cuda.memory.free(new_mqa_v) catch |err| log.warn("nemochonk new_mqa_v free failed: {t}", .{err});
        const new_mtp_k: DevicePtr = if (new_mtp_bytes > 0) try cuda.memory.alloc(new_mtp_bytes) else 0;
        errdefer if (new_mtp_k != 0) cuda.memory.free(new_mtp_k) catch |err| log.warn("nemochonk new_mtp_k free failed: {t}", .{err});
        const new_mtp_v: DevicePtr = if (new_mtp_bytes > 0) try cuda.memory.alloc(new_mtp_bytes) else 0;
        errdefer if (new_mtp_v != 0) cuda.memory.free(new_mtp_v) catch |err| log.warn("nemochonk new_mtp_v free failed: {t}", .{err});

        const keep = @min(copy_len, @min(old_cap, new_cap));
        if (keep > 0) {
            const copy_b: usize = @as(usize, keep) * kv_row_bytes;
            for (0..num_mqa_blocks) |l| {
                try cuda.memory.copyDtoDAsync(new_mqa_k + l * new_stride, self.mqa_k_cache + l * self.mqa_kv_layer_stride, copy_b, self.stream);
                try cuda.memory.copyDtoDAsync(new_mqa_v + l * new_stride, self.mqa_v_cache + l * self.mqa_kv_layer_stride, copy_b, self.stream);
            }
            if (new_mtp_k != 0 and self.mtp_k_cache != 0) {
                try cuda.memory.copyDtoDAsync(new_mtp_k, self.mtp_k_cache, copy_b, self.stream);
                try cuda.memory.copyDtoDAsync(new_mtp_v, self.mtp_v_cache, copy_b, self.stream);
            }
            try self.stream.synchronize();
        }

        if (self.mtp_v_cache != 0) cuda.memory.free(self.mtp_v_cache) catch |err| log.warn("nemochonk old mtp_v free failed: {t}", .{err});
        if (self.mtp_k_cache != 0) cuda.memory.free(self.mtp_k_cache) catch |err| log.warn("nemochonk old mtp_k free failed: {t}", .{err});
        cuda.memory.free(self.mqa_v_cache) catch |err| log.warn("nemochonk old mqa_v free failed: {t}", .{err});
        cuda.memory.free(self.mqa_k_cache) catch |err| log.warn("nemochonk old mqa_k free failed: {t}", .{err});
        self.mqa_k_cache = new_mqa_k;
        self.mqa_v_cache = new_mqa_v;
        self.mtp_k_cache = new_mtp_k;
        self.mtp_v_cache = new_mtp_v;
        self.mqa_kv_layer_stride = new_stride;
        self.kv_cap = new_cap;
        self.kv_used_len = keep;

        try self.dsa_state.grow(new_cap, keep, self.stream);

        // Reclaim freed old-KV VRAM back into hot MoE slabs ONLY when we shrank the cache
        // (or explicitly shrank `kv_cap` on `reclaimKvToInitial`), preserving warm slabs otherwise!
        if (did_shrink_cache or new_cap < old_cap) {
            _ = try self.cache.resizeHotSlabs(self.cfg.hot_expert_budget_mib, self.cfg.vram_ceiling_bytes, eff_mtp_pin, self.stream);
            self.slab_pool = self.cache.slab_pool;
            self.num_slabs = self.cache.policy.num_cache_slabs;
            self.syncSlabTelemetry();
        }

        log.info("NemoChonk dynamic KV pool: kv_cap {d} -> {d} ({s}, kept {d} tok), hot_slabs {d} -> {d}", .{
            old_cap,
            new_cap,
            dsa_mod.kvModeName(self.kv_mode),
            keep,
            old_slabs,
            self.num_slabs,
        });
    }

    /// Zeroes all 32 GDP recurrent/conv states and DSA radix counters (call before a new sequence).
    pub fn resetState(self: *NemoChonkEngine) cuda.Error!void {
        try self.cache.drainAsync();
        self.cache.policy.decayAll(0.85);
        self.next_free_slab = self.cache.policy.filledSlabs();
        self.kv_used_len = 0;
        try cuda.memory.memsetD8(self.gdp_conv_state, 0, num_gdp_blocks * 16896 * 3 * 4);
        try cuda.memory.memsetD8(self.gdp_ssm_state, 0, num_gdp_blocks * 24 * 64 * 128 * 4);
        try self.dsa_state.reset();
    }

    fn launchGemvQ8(self: *NemoChonkEngine, w: DevicePtr, x_q8: DevicePtr, x_sc: DevicePtr, out: DevicePtr, n_rows: u32, k_cols: u32, act_mode: u32) cuda.Error!void {
        return self.launchGemvQ8Batch(w, x_q8, x_sc, out, n_rows, k_cols, 1, act_mode);
    }

    /// Launches batched `Q8_0` GEMV (`W in 1..8`) reading weights ONCE via `LDG.E.128`.
    /// Dispatches zero-idle-lane single-wave sub-warp kernels for `K=1536` (`gdp.wo`)
    /// and `K=768` (`up_proj`) identically across `W in 1..4` (100% bit-exact!).
    pub fn launchGemvQ8Batch(self: *NemoChonkEngine, w: DevicePtr, x_q8: DevicePtr, x_sc: DevicePtr, out: DevicePtr, n_rows: u32, k_cols: u32, n_tok: u32, act_mode: u32) cuda.Error!void {
        if (act_mode == 0 and n_tok >= 1 and n_tok <= 4) {
            if (k_cols == 1536) {
                return cuda.launch(self.k.gemv_q8_k1536[n_tok - 1], .{
                    .grid = .{ .x = (n_rows + 7) / 8 },
                    .block = .{ .x = 128 },
                    .stream = self.stream,
                }, .{ w, x_q8, x_sc, out, n_rows });
            }
            if (k_cols == 768) {
                return cuda.launch(self.k.gemv_q8_k768[n_tok - 1], .{
                    .grid = .{ .x = (n_rows + 15) / 16 },
                    .block = .{ .x = 128 },
                    .stream = self.stream,
                }, .{ w, x_q8, x_sc, out, n_rows });
            }
        }
        const grid_x = (n_rows + 3) / 4;
        switch (n_tok) {
            1 => try cuda.launch(self.k.gemv_q8, .{
                .grid = .{ .x = grid_x },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ w, x_q8, x_sc, out, n_rows, k_cols, act_mode }),
            2 => try cuda.launch(self.k.gemv_q8_batch2, .{
                .grid = .{ .x = grid_x },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ w, x_q8, x_sc, out, n_rows, k_cols, act_mode }),
            3 => try cuda.launch(self.k.gemv_q8_batch3, .{
                .grid = .{ .x = grid_x },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ w, x_q8, x_sc, out, n_rows, k_cols, act_mode }),
            4 => try cuda.launch(self.k.gemv_q8_batch4, .{
                .grid = .{ .x = grid_x },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ w, x_q8, x_sc, out, n_rows, k_cols, act_mode }),
            else => try cuda.launch(self.k.gemv_q8_batch, .{
                .grid = .{ .x = grid_x },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ w, x_q8, x_sc, out, n_rows, k_cols, n_tok, act_mode }),
        }
    }

    /// Launches fused 6-way GDP input `Q8_0` GEMV (`18528` contiguous rows, `#137`).
    pub fn launchGemvQ8FusedGdp(self: *NemoChonkEngine, wq: DevicePtr, n_tok: u32) cuda.Error!void {
        switch (n_tok) {
            2 => try cuda.launch(self.k.gemv_q8_fused_gdp_batch2, .{
                .grid = .{ .x = 18528 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, self.d_gate, self.d_decay, self.d_beta, @as(u32, dim) }),
            3 => try cuda.launch(self.k.gemv_q8_fused_gdp_batch3, .{
                .grid = .{ .x = 18528 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, self.d_gate, self.d_decay, self.d_beta, @as(u32, dim) }),
            4 => try cuda.launch(self.k.gemv_q8_fused_gdp_batch4, .{
                .grid = .{ .x = 18528 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, self.d_gate, self.d_decay, self.d_beta, @as(u32, dim) }),
            else => try cuda.launch(self.k.gemv_q8_fused_gdp, .{
                .grid = .{ .x = 18528 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, self.d_gate, self.d_decay, self.d_beta, @as(u32, dim), n_tok }),
        }
    }

    /// Launches fused 3-way MQA input `Q8_0` GEMV (`4608` contiguous rows, `#137`).
    pub fn launchGemvQ8FusedMqa(self: *NemoChonkEngine, wq: DevicePtr, n_tok: u32) cuda.Error!void {
        switch (n_tok) {
            2 => try cuda.launch(self.k.gemv_q8_fused_mqa_batch2, .{
                .grid = .{ .x = 4608 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, @as(u32, dim) }),
            3 => try cuda.launch(self.k.gemv_q8_fused_mqa_batch3, .{
                .grid = .{ .x = 4608 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, @as(u32, dim) }),
            4 => try cuda.launch(self.k.gemv_q8_fused_mqa_batch4, .{
                .grid = .{ .x = 4608 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, @as(u32, dim) }),
            else => try cuda.launch(self.k.gemv_q8_fused_mqa, .{
                .grid = .{ .x = 4608 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, self.d_k_raw, self.d_v_raw, @as(u32, dim), n_tok }),
        }
    }

    /// Launches fused 2-way Shortcut MoE prologue `Q8_0` GEMV (`1280` contiguous rows, `#137`).
    pub fn launchGemvQ8FusedMoePro(self: *NemoChonkEngine, gate: DevicePtr, n_tok: u32) cuda.Error!void {
        switch (n_tok) {
            2 => try cuda.launch(self.k.gemv_q8_fused_moe_pro_batch2, .{
                .grid = .{ .x = 1280 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ gate, self.d_x_q8, self.d_x_sc, self.d_router_logits, self.d_routed_in, @as(u32, dim) }),
            3 => try cuda.launch(self.k.gemv_q8_fused_moe_pro_batch3, .{
                .grid = .{ .x = 1280 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ gate, self.d_x_q8, self.d_x_sc, self.d_router_logits, self.d_routed_in, @as(u32, dim) }),
            4 => try cuda.launch(self.k.gemv_q8_fused_moe_pro_batch4, .{
                .grid = .{ .x = 1280 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ gate, self.d_x_q8, self.d_x_sc, self.d_router_logits, self.d_routed_in, @as(u32, dim) }),
            else => try cuda.launch(self.k.gemv_q8_fused_moe_pro, .{
                .grid = .{ .x = 1280 / 4 },
                .block = .{ .x = 128 },
                .stream = self.stream,
            }, .{ gate, self.d_x_q8, self.d_x_sc, self.d_router_logits, self.d_routed_in, @as(u32, dim), n_tok }),
        }
    }

    /// Quantizes `n_elems` FP32 values into `(out_q8, out_sc)` (`n_elems` multiple of 32).
    pub fn launchQuantQ8(self: *NemoChonkEngine, src: DevicePtr, out_q8: DevicePtr, out_sc: DevicePtr, n_elems: u32) cuda.Error!void {
        const grid_x = (n_elems + 255) / 256;
        try cuda.launch(self.k.quantize_q8, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 256 },
            .stream = self.stream,
        }, .{ src, out_q8, out_sc, n_elems });
    }

    /// Quantizes MoE expert inputs (`n_elems` multiple of 256) into `(out_q8, out_sc)`:
    /// applies fused `SealKV RHT-256` before `Q8_0` in `g8i8` mode, or plain `Q8_0` in `MXFP4` mode.
    pub fn launchMoeInputQuant(self: *NemoChonkEngine, src: DevicePtr, out_q8: DevicePtr, out_sc: DevicePtr, n_elems: u32) cuda.Error!void {
        if (self.ckpt.is_g8i8) {
            std.debug.assert((n_elems % 256) == 0);
            try cuda.launch(self.k.rht256_quant_q8, .{
                .grid = .{ .x = n_elems / 256 },
                .block = .{ .x = 32 },
                .stream = self.stream,
            }, .{ src, out_q8, out_sc });
        } else {
            try self.launchQuantQ8(src, out_q8, out_sc, n_elems);
        }
    }

    /// Promotes one cold expert `(moe_slot, expert_id)` from `mmap` into a GPU VRAM slab.
    pub fn promoteExpert(self: *NemoChonkEngine, moe_slot: u8, expert_id: u16) cuda.Error!bool {
        const ok = try self.cache.promoteSync(&self.ckpt, moe_slot, expert_id, false);
        self.next_free_slab = self.cache.policy.filledSlabs();
        return ok;
    }

    /// Updates `self.next_free_slab` telemetry mirror from `self.cache.policy`.
    pub fn syncSlabTelemetry(self: *NemoChonkEngine) void {
        self.next_free_slab = self.cache.policy.filledSlabs();
    }

    /// Reconfigures `cold_policy` (`.silent` / `.balanced` / `.max`), CPU worker
    /// count, and spin-wait mode live without reloading model weights.
    pub fn setColdPolicy(self: *NemoChonkEngine, policy: ColdPolicy, cpu_threads_override: usize, spin_override: ?bool) Error!void {
        const nw = cache_mod.resolveWorkerCount(policy, cpu_threads_override);
        const sw = cache_mod.resolveSpinWait(policy, spin_override);
        const next_pool = CpuMxfp4Pool.initWithOptions(self.gpa, self.io, nw, sw) catch return error.OutOfMemory;
        errdefer next_pool.deinit();
        if (self.ckpt.is_g8i8) try next_pool.setG8i8Mode(true);
        self.cpu_pool.deinit();
        self.cpu_pool = next_pool;
        self.cfg.cold_policy = policy;
        self.cfg.cpu_threads = cpu_threads_override;
        self.cfg.cpu_spin_wait = spin_override;
        if (policy == .silent) {
            // Tighten Linux hrtimer slack from 50 us -> 1 us so 15 us quiet polling has ~7 us avg jitter!
            _ = std.os.linux.prctl(29, 1_000, 0, 0, 0);
        }
    }

    /// Runs a 2-stage GPU Register-Tournament Top-64 reduction over the `w` (`1..4`)
    /// active logit rows in `self.d_logits` (`vocab_size = 262,144`), copying back ONLY
    /// `64` descending-sorted `(token_id, logit)` pairs per row (`512 B/row` DtoH instead
    /// of `3.14 MiB` + scalar CPU scan!). Ties break deterministically by smallest `token_id`.
    pub fn extractTopKLogits(
        self: *NemoChonkEngine,
        w: usize,
        out_ids: *[max_batch][64]u32,
        out_vals: *[max_batch][64]f32,
    ) Error!void {
        std.debug.assert(w >= 1 and w <= max_batch);
        const w_u32: u32 = @intCast(w);
        try cuda.launch(self.k.topk64_stage1_batch, .{
            .grid = .{ .x = 64, .y = w_u32 },
            .block = .{ .x = 256 },
            .stream = self.stream,
        }, .{ self.d_logits, self.d_topk_part_val, self.d_topk_part_idx, @as(u32, vocab_size) });
        try cuda.launch(self.k.topk64_stage2_batch, .{
            .grid = .{ .x = w_u32 },
            .block = .{ .x = 256 },
            .stream = self.stream,
        }, .{ self.d_topk_part_val, self.d_topk_part_idx, self.d_topk_out_ids, self.d_topk_out_vals });

        const pack_bytes: usize = max_batch * 64 * 8;
        try cuda.memory.copyDtoHAsync(self.host_xfer[0..pack_bytes], self.d_topk_out_ids, self.stream);
        try self.syncStream();

        const ids_flat: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, self.host_xfer[0 .. max_batch * 64 * 4]));
        const vals_flat: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, self.host_xfer[max_batch * 64 * 4 .. pack_bytes]));
        for (0..w) |row| {
            @memcpy(&out_ids[row], ids_flat[row * 64 .. (row + 1) * 64]);
            @memcpy(&out_vals[row], vals_flat[row * 64 .. (row + 1) * 64]);
        }
    }

    /// Enables or disables DFlash-2 post-block `block_readout` tap capture into `self.taps_dev`.
    pub fn setTapCapture(self: *NemoChonkEngine, enabled: bool) void {
        self.tap_capture_enabled = enabled;
    }

    /// Verifies a speculative draft block `tokens` (`1 <= tokens.len <= 8`) at `pos0`,
    /// saving GDP `H=3` rollback snapshots (`0..W-1`) and optionally capturing the 5
    /// post-block `block_readout` taps (`[0, 10, 19, 29, 39]`) into `taps_out`
    /// (`[5, max_batch, dim]` FP32; pass `self.taps_dev` or a caller GPU buffer).
    pub fn verifyDraftBlock(
        self: *NemoChonkEngine,
        tokens: []const u32,
        pos0: u32,
        taps_out: ?DevicePtr,
    ) Error!mtp_mod.BatchVerifyResult {
        return mtp_mod.verifyDraftBlock(self, tokens, pos0, taps_out);
    }

    /// Runs one full 40-block forward pass for `token_id` at sequence position `pos`.
    pub fn stepToken(self: *NemoChonkEngine, token_id: u32, pos: u32, capture: ?*Capture) Error!StepStats {
        var emb: [dim]f32 = undefined;
        self.ckpt.lookupEmbedF32(token_id, &emb);
        return self.stepEmbed(&emb, pos, capture);
    }

    /// Runs one full 40-block forward pass from an explicit continuous embedding vector
    /// `emb [dim]f32` at sequence position `pos` (used by `stepToken` and LaTER `#133`).
    pub fn stepEmbed(self: *NemoChonkEngine, emb: *const [dim]f32, pos: u32, capture: ?*Capture) Error!StepStats {
        if (pos >= self.cfg.max_ctx) return error.ContextFull;
        try self.ensureKvCapacity(pos + 1);
        self.kv_used_len = @max(self.kv_used_len, pos + 1);

        var stats = StepStats{};
        var promote_queue: [num_moe_blocks * 10]struct { slot: u8, eid: u16 } = undefined;
        var promote_len: usize = 0;

        // 1. Broadcast embedding to all 3 residual streams on GPU (via pinned async copy on `self.stream`)
        const emb_bytes = std.mem.sliceAsBytes(emb);
        const st_off: usize = 8192;
        @memcpy(self.host_xfer[st_off..][0 .. dim * 4], emb_bytes);
        @memcpy(self.host_xfer[st_off + dim * 4 ..][0 .. dim * 4], emb_bytes);
        @memcpy(self.host_xfer[st_off + 2 * dim * 4 ..][0 .. dim * 4], emb_bytes);
        try cuda.memory.copyHtoDAsync(self.d_streams, self.host_xfer[st_off..][0 .. 3 * dim * 4], self.stream);

        // 2. Run all 40 decoder blocks
        for (self.ckpt.blocks, 0..) |bw, bi| {
            const sp = bw.spec;
            var n_hot: u32 = 0;
            var n_pcie: u32 = 0;
            var n_cpu: usize = 0;
            var hot_slabs: [10]u32 = undefined;
            var hot_weights: [10]f32 = undefined;
            var pcie_eids: [10]u16 = undefined;
            var pcie_slabs: [10]u32 = undefined;
            var pcie_weights: [10]f32 = undefined;

            // --- A. Shortcut MoE Prologue (PRE-attention, ZERO-BUBBLE async `#137`!) ---
            if (sp.ffn == .moe) {
                try cuda.launch(self.k.wide_read_norm_q8, .{
                    .grid = .{ .x = 1 },
                    .block = .{ .x = 768 },
                    .stream = self.stream,
                }, .{ self.d_streams, bw.moe_ffn.shortcut_read_logit, bw.moe_ffn.shortcut_norm, self.d_x_f32, self.d_x_q8, self.d_x_sc, eps });

                try self.launchGemvQ8FusedMoePro(bw.moe_ffn.gate, 1);
                try cuda.launch(self.k.router_topk, .{
                    .grid = .{ .x = 1 },
                    .block = .{ .x = 32 },
                    .stream = self.stream,
                }, .{ self.d_router_logits, bw.moe_ffn.router_biases, self.d_top_ids, self.d_top_weights, routed_scale });
                try self.launchMoeInputQuant(self.d_routed_in, self.d_routed_in_q8, self.d_routed_in_sc, 768);
                // Single contiguous pinned DtoH transfer of (top_ids @ +0, top_weights @ +512, routed_in @ +1024);
                // record `router_ev` WITHOUT stalling the stream so Attention/GDP + Shared launch immediately!
                try cuda.memory.copyDtoHAsync(self.host_xfer[0 .. router_in_off + 768 * 4], self.d_top_ids, self.stream);
                try self.router_ev.record(self.stream);
            }

            // --- B. Attention / Mixer (GDP or NoPE Sparse MQA) — queued immediately with ZERO GPU bubble! ---
            try cuda.launch(self.k.wide_read_norm_q8, .{
                .grid = .{ .x = 1 },
                .block = .{ .x = 768 },
                .stream = self.stream,
            }, .{ self.d_streams, bw.attn_read_logit, bw.attn_norm, self.d_x_f32, self.d_x_q8, self.d_x_sc, eps });

            if (sp.mixer == .gdp) {
                try self.launchGemvQ8FusedGdp(bw.gdp.wq, 1);

                const conv_ptr = self.gdp_conv_state + @as(usize, sp.mixer_slot) * 16896 * 3 * 4;
                const ssm_ptr = self.gdp_ssm_state + @as(usize, sp.mixer_slot) * 24 * 64 * 128 * 4;

                try cuda.launch(self.k.gdp_conv_silu, .{
                    .grid = .{ .x = 66 },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{ self.d_q_raw, self.d_k_raw, self.d_v_raw, conv_ptr, bw.gdp.conv_w, self.d_qkv_act });

                try cuda.launch(self.k.gdp_delta_fast, .{
                    .grid = .{ .x = 24, .y = 16 },
                    .block = .{ .x = 128 },
                    .stream = self.stream,
                }, .{ self.d_qkv_act, self.d_decay, self.d_beta, bw.gdp.a_log, bw.gdp.dt_bias, ssm_ptr, ssm_ptr, self.d_attn_out, @as(u32, 1), @as(u32, 0) });

                try cuda.launch(self.k.gdp_o_norm_q8, .{
                    .grid = .{ .x = 24, .y = 1 },
                    .block = .{ .x = 64 },
                    .stream = self.stream,
                }, .{ self.d_attn_out, self.d_gate, bw.gdp.o_norm, self.d_x_q8, self.d_x_sc, eps });
                try self.launchGemvQ8(bw.gdp.wo, self.d_x_q8, self.d_x_sc, self.d_mixer_out, dim, 1536, 0);
            } else {
                try self.launchGemvQ8FusedMqa(bw.mqa.wq, 1);

                const use_sparse = try self.dsa_state.scoreAndSelectTopK(
                    self,
                    bw.mqa.indexer,
                    sp.mixer_slot,
                    self.d_x_f32,
                    self.d_x_q8,
                    self.d_x_sc,
                    pos,
                    1,
                );
                const kc_ptr = self.mqa_k_cache + @as(usize, sp.mixer_slot) * self.mqa_kv_layer_stride;
                const vc_ptr = self.mqa_v_cache + @as(usize, sp.mixer_slot) * self.mqa_kv_layer_stride;
                try self.dsa_state.runMqaAttention(
                    self,
                    self.d_q_raw,
                    self.d_k_raw,
                    self.d_v_raw,
                    kc_ptr,
                    vc_ptr,
                    self.d_attn_out,
                    pos,
                    1,
                    use_sparse,
                );

                try self.launchQuantQ8(self.d_attn_out, self.d_x_q8, self.d_x_sc, 4096);
                try self.launchGemvQ8(bw.mqa.wo, self.d_x_q8, self.d_x_sc, self.d_mixer_out, dim, 4096, 0);
            }

            // Write mixer_out into 3-stream wide residual
            try cuda.launch(self.k.wide_write, .{
                .grid = .{ .x = 12 },
                .block = .{ .x = 256 },
                .stream = self.stream,
            }, .{ self.d_streams, self.d_mixer_out, self.d_mixer_out, bw.attn_write_logit, bw.attn_ret_logit, @as(u32, 0) });

            // --- C. FFN (Dense or Shared + Hot GPU MoE + CPU Cold MoE join) ---
            if (sp.ffn == .dense) {
                try cuda.launch(self.k.wide_read_norm_q8, .{
                    .grid = .{ .x = 1 },
                    .block = .{ .x = 768 },
                    .stream = self.stream,
                }, .{ self.d_streams, bw.dense_ffn.read_logit, bw.dense_ffn.norm, self.d_x_f32, self.d_x_q8, self.d_x_sc, eps });
                try self.launchGemvQ8(bw.dense_ffn.w1, self.d_x_q8, self.d_x_sc, self.d_ffn_h1, 12288, dim, 1);
                try self.launchQuantQ8(self.d_ffn_h1, self.d_x_q8, self.d_x_sc, 12288);
                try self.launchGemvQ8(bw.dense_ffn.w2, self.d_x_q8, self.d_x_sc, self.d_shared_out, dim, 12288, 0);
                try cuda.launch(self.k.wide_write, .{
                    .grid = .{ .x = 12 },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{ self.d_streams, self.d_shared_out, self.d_shared_out, bw.dense_ffn.write_logit, bw.dense_ffn.ret_logit, @as(u32, 0) });
                if (self.cfg.enable_promotion and self.cfg.async_promotion and self.cache.policy.hasQueuedCandidates()) {
                    stats.promoted += try self.cache.pumpAsync(&self.ckpt, self.stream, 1, false);
                }
            } else if (sp.ffn == .moe) {
                // Post-attention Shared Expert — queued BEFORE waiting on `router_ev` so GPU stays 100% fed!
                try cuda.launch(self.k.wide_read_norm_q8, .{
                    .grid = .{ .x = 1 },
                    .block = .{ .x = 768 },
                    .stream = self.stream,
                }, .{ self.d_streams, bw.moe_ffn.ffn_read_logit, bw.moe_ffn.ffn_norm, self.d_x_f32, self.d_x_q8, self.d_x_sc, eps });
                try self.launchGemvQ8(bw.moe_ffn.shared_w1, self.d_x_q8, self.d_x_sc, self.d_ffn_h1, 4096, dim, 1);
                try self.launchQuantQ8(self.d_ffn_h1, self.d_x_q8, self.d_x_sc, 4096);
                try self.launchGemvQ8(bw.moe_ffn.shared_w2, self.d_x_q8, self.d_x_sc, self.d_shared_out, dim, 4096, 0);

                // Wait ONLY on `router_ev` (GPU is already executing Mixer + Shared Expert in parallel!)
                try self.syncEvent(self.router_ev);

                const top_ids: *const [10]u32 = @ptrCast(@alignCast(self.host_xfer[0..40].ptr));
                const top_weights: *const [10]f32 = @ptrCast(@alignCast(self.host_xfer[router_weights_off..][0..40].ptr));
                const routed_in: *const [768]f32 = @ptrCast(@alignCast(self.host_xfer[router_in_off..][0 .. 768 * 4].ptr));

                if (capture) |cap| {
                    cap.router_ids[sp.moe_slot] = top_ids.*;
                    cap.router_weights[sp.moe_slot] = top_weights.*;
                    if (cap.router_latent) |rl| rl[sp.moe_slot] = routed_in.*;
                }

                _ = try self.cache.pollAsync();
                self.cache.policy.decaySlot(sp.moe_slot, 1);

                var all_cold_eids: [10]u16 = undefined;
                var all_cold_wts: [10]f32 = undefined;
                var n_cold_total: usize = 0;

                for (0..10) |ki| {
                    const eid: u16 = @intCast(top_ids[ki]);
                    const wt = top_weights[ki];
                    self.cache.policy.recordAccess(sp.moe_slot, eid, wt);
                    const slab = self.cache.policy.slab_map[sp.moe_slot][eid];
                    if (slab != cold_sentinel) {
                        hot_slabs[n_hot] = slab;
                        hot_weights[n_hot] = wt;
                        n_hot += 1;
                    } else {
                        all_cold_eids[n_cold_total] = eid;
                        all_cold_wts[n_cold_total] = wt;
                        n_cold_total += 1;
                    }
                }

                var cold_jobs: [10]ColdJob = undefined;
                const has_ring = self.cache.policy.num_ring > 0;
                for (0..n_cold_total) |ci| {
                    const eid = all_cold_eids[ci];
                    const use_pcie = cache_mod.shouldUsePcieCold(
                        self.cfg.cold_policy,
                        eid,
                        self.cpu_pool.n_workers,
                        has_ring,
                    ) and n_pcie < self.cache.policy.num_ring;
                    if (use_pcie) {
                        pcie_eids[n_pcie] = eid;
                        pcie_weights[n_pcie] = all_cold_wts[ci];
                        n_pcie += 1;
                    } else {
                        if (self.ckpt.is_g8i8) {
                            const g8p = self.ckpt.g8i8_experts.?[sp.moe_slot][eid];
                            cold_jobs[n_cpu] = .{
                                .w1_q = g8p.w1,
                                .w1_s = g8p.w1,
                                .w2_q = g8p.w2,
                                .w2_s = g8p.w2,
                                .weight = all_cold_wts[ci],
                            };
                        } else {
                            const ptrs = self.ckpt.experts[sp.moe_slot][eid];
                            cold_jobs[n_cpu] = .{
                                .w1_q = ptrs.w1_q,
                                .w1_s = ptrs.w1_s,
                                .w2_q = ptrs.w2_q,
                                .w2_s = ptrs.w2_s,
                                .weight = all_cold_wts[ci],
                            };
                        }
                        n_cpu += 1;
                        if (self.cfg.enable_promotion) {
                            if (self.cfg.async_promotion) {
                                self.cache.policy.enqueueCandidate(sp.moe_slot, eid);
                            } else if (promote_len < promote_queue.len) {
                                promote_queue[promote_len] = .{ .slot = sp.moe_slot, .eid = eid };
                                promote_len += 1;
                            }
                        }
                    }
                }
                stats.hot_experts += n_hot;
                stats.cold_experts += @intCast(n_cold_total);
                self.total_hot += n_hot;
                self.total_cold += n_cold_total;

                // DISPATCH CPU COLD EXPERTS NOW — OVERLAPS WITH ATTENTION + SHARED + HOT!
                if (n_cpu > 0) {
                    self.cpu_pool.dispatch(routed_in, cold_jobs[0..n_cpu]);
                }

                // GPU Hot-Cache MXFP4 / g8i8 experts (still overlapping with CPU cold experts!)
                const k_hot_w1 = if (self.ckpt.is_g8i8) self.k.g8i8_hot_w1 else self.k.mxfp4_hot_w1;
                const k_hot_w2 = if (self.ckpt.is_g8i8) self.k.g8i8_hot_w2_accum else self.k.mxfp4_hot_w2_accum;
                const w1_grid_x: u32 = if (self.ckpt.is_g8i8) 128 else 1024;
                const w1_block_x: u32 = if (self.ckpt.is_g8i8) 256 else 128;
                if (n_hot > 0) {
                    // Canonical slab_id ascending order matches `stepBatch` (`W=1 == W=2..4` FP32 sum order!)
                    var si: usize = 1;
                    while (si < n_hot) : (si += 1) {
                        const ks = hot_slabs[si];
                        const kw = hot_weights[si];
                        var sj: usize = si;
                        while (sj > 0 and hot_slabs[sj - 1] > ks) : (sj -= 1) {
                            hot_slabs[sj] = hot_slabs[sj - 1];
                            hot_weights[sj] = hot_weights[sj - 1];
                        }
                        hot_slabs[sj] = ks;
                        hot_weights[sj] = kw;
                    }
                    const hs_off: usize = 4096;
                    const hw_off: usize = 4096 + 64;
                    @memcpy(self.host_xfer[hs_off..][0 .. n_hot * 4], std.mem.sliceAsBytes(hot_slabs[0..n_hot]));
                    @memcpy(self.host_xfer[hw_off..][0 .. n_hot * 4], std.mem.sliceAsBytes(hot_weights[0..n_hot]));
                    try cuda.memory.copyHtoDAsync(self.d_hot_slabs, self.host_xfer[hs_off..][0 .. n_hot * 4], self.stream);
                    try cuda.memory.copyHtoDAsync(self.d_hot_weights, self.host_xfer[hw_off..][0 .. n_hot * 4], self.stream);
                    try cuda.launch(k_hot_w1, .{
                        .grid = .{ .x = w1_grid_x, .y = n_hot },
                        .block = .{ .x = w1_block_x },
                        .stream = self.stream,
                    }, .{ self.slab_pool, self.d_hot_slabs, self.d_routed_in_q8, self.d_routed_in_sc, self.d_hot_h1 });
                    try self.launchMoeInputQuant(self.d_hot_h1, self.d_hot_h1_q8, self.d_hot_h1_sc, n_hot * 4096);
                    try cuda.launch(k_hot_w2, .{
                        .grid = .{ .x = 192 },
                        .block = .{ .x = 128 },
                        .stream = self.stream,
                    }, .{ self.slab_pool, self.d_hot_slabs, self.d_hot_weights, self.d_hot_h1_q8, self.d_hot_h1_sc, self.d_gpu_acc, n_hot, @as(u32, 0) });
                }

                // PCIe DMA-streamed cold experts -> GPU ephemeral ring (`ColdPolicy`: .silent / .balanced / .max)
                // Runs pipelined pack+HtoD right after Attention+Shared+Hot are queued on `self.stream`!
                if (n_pcie > 0) {
                    for (0..n_pcie) |p| {
                        pcie_slabs[p] = try self.cache.stageColdToRing(&self.ckpt, p, sp.moe_slot, pcie_eids[p], self.cfg.cold_policy == .silent);
                    }
                    const cs_off: usize = 4096 + 3200;
                    const cw_off: usize = cs_off + 64;
                    @memcpy(self.host_xfer[cs_off..][0 .. n_pcie * 4], std.mem.sliceAsBytes(pcie_slabs[0..n_pcie]));
                    @memcpy(self.host_xfer[cw_off..][0 .. n_pcie * 4], std.mem.sliceAsBytes(pcie_weights[0..n_pcie]));
                    try cuda.memory.copyHtoDAsync(self.d_cold_slabs, self.host_xfer[cs_off..][0 .. n_pcie * 4], self.stream);
                    try cuda.memory.copyHtoDAsync(self.d_cold_weights, self.host_xfer[cw_off..][0 .. n_pcie * 4], self.stream);
                    for (0..n_pcie) |p| try self.cache.waitColdRingH2D(self.stream, p);
                    try cuda.launch(k_hot_w1, .{
                        .grid = .{ .x = w1_grid_x, .y = n_pcie },
                        .block = .{ .x = w1_block_x },
                        .stream = self.stream,
                    }, .{ self.slab_pool, self.d_cold_slabs, self.d_routed_in_q8, self.d_routed_in_sc, self.d_hot_h1 });
                    try self.launchMoeInputQuant(self.d_hot_h1, self.d_hot_h1_q8, self.d_hot_h1_sc, n_pcie * 4096);
                    try cuda.launch(k_hot_w2, .{
                        .grid = .{ .x = 192 },
                        .block = .{ .x = 128 },
                        .stream = self.stream,
                    }, .{ self.slab_pool, self.d_cold_slabs, self.d_cold_weights, self.d_hot_h1_q8, self.d_hot_h1_sc, self.d_gpu_acc, n_pcie, @as(u32, if (n_hot > 0) 1 else 0) });
                    for (0..n_pcie) |p| {
                        if (self.cfg.enable_promotion) {
                            if (self.cache.policy.tryClaimRingPromotion(p, sp.moe_slot, pcie_eids[p])) {
                                stats.promoted += 1;
                            }
                        }
                        try self.cache.recordColdRingComp(self.stream, p);
                    }
                } else if (n_cpu == 0 and self.cfg.enable_promotion and self.cfg.async_promotion and self.cache.policy.hasQueuedCandidates()) {
                    // Idle DDR4 + copy_stream layer -> opportunistic zero-stall async promotion!
                    stats.promoted += try self.cache.pumpAsync(&self.ckpt, self.stream, 1, false);
                }

                // Join CPU cold experts (overlapped across Attention + Shared + GPU Hot!)
                if (n_cpu > 0) {
                    const t_w0 = std.Io.Clock.awake.now(self.io).nanoseconds;
                    const cpu_acc = self.cpu_pool.wait();
                    const t_w1 = std.Io.Clock.awake.now(self.io).nanoseconds;
                    if (t_w1 > t_w0) stats.cpu_wait_us += @intCast(@divTrunc(t_w1 - t_w0, 1000));
                    const cpu_off: usize = 4096 + 128;
                    @memcpy(self.host_xfer[cpu_off..][0 .. 768 * 4], std.mem.sliceAsBytes(cpu_acc));
                    try cuda.memory.copyHtoDAsync(self.d_cpu_acc, self.host_xfer[cpu_off..][0 .. 768 * 4], self.stream);
                }

                // Epilogue: combine GPU + CPU partials -> latent RMSNorm -> Q8 -> up_proj -> wide_write
                try cuda.launch(self.k.routed_epilogue_norm_q8, .{
                    .grid = .{ .x = 1 },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{ self.d_gpu_acc, self.d_cpu_acc, bw.moe_ffn.latent_norm, self.d_x_q8, self.d_x_sc, @as(u32, if (n_hot + n_pcie > 0) 1 else 0), @as(u32, if (n_cpu > 0) 1 else 0), eps });
                try self.launchGemvQ8(bw.moe_ffn.up_proj, self.d_x_q8, self.d_x_sc, self.d_routed_out, dim, 768, 0);
                try cuda.launch(self.k.wide_write, .{
                    .grid = .{ .x = 12 },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{ self.d_streams, self.d_routed_out, self.d_shared_out, bw.moe_ffn.ffn_write_logit, bw.moe_ffn.ffn_ret_logit, @as(u32, 1) });
            }

            if (self.tap_capture_enabled) {
                if (dflash_hooks.tapSlotForBlock(bi)) |tap_idx| {
                    try cuda.launch(self.k.wide_readout_tap_batch, .{
                        .grid = .{ .x = 12, .y = 1 },
                        .block = .{ .x = 256 },
                        .stream = self.stream,
                    }, .{ self.d_streams, self.ckpt.wide_readout_logit, self.taps_dev + tap_idx * dflash_hooks.tap_slot_bytes });
                }
            }

            if (capture) |cap| {
                if (cap.block_streams[bi]) |dst| {
                    try self.stream.synchronize();
                    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), self.d_streams);
                }
            }
        }

        // 3. Final Wide Residual Readout + RMSNorm + Q8 LM Head + GPU Argmax
        try cuda.launch(self.k.wide_read_norm_q8, .{
            .grid = .{ .x = 1 },
            .block = .{ .x = 768 },
            .stream = self.stream,
        }, .{ self.d_streams, self.ckpt.wide_readout_logit, self.ckpt.final_norm, self.d_x_f32, self.d_x_q8, self.d_x_sc, eps });

        try self.launchGemvQ8(self.ckpt.lm_head, self.d_x_q8, self.d_x_sc, self.d_logits, vocab_size, dim, 0);
        try cuda.launch(self.k.argmax_stage1, .{
            .grid = .{ .x = 256 },
            .block = .{ .x = 256 },
            .stream = self.stream,
        }, .{ self.d_logits, self.d_am_val, self.d_am_idx, @as(u32, vocab_size) });
        try cuda.launch(self.k.argmax_stage2, .{
            .grid = .{ .x = 1 },
            .block = .{ .x = 256 },
            .stream = self.stream,
        }, .{ self.d_am_val, self.d_am_idx, self.d_best_id, self.d_best_val });

        try self.syncStream();

        var best_id: [1]u32 = undefined;
        var best_val: [1]f32 = undefined;
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&best_id), self.d_best_id);
        try cuda.memory.copyDtoH(std.mem.sliceAsBytes(&best_val), self.d_best_val);
        stats.next_token = best_id[0];
        stats.max_logit = best_val[0];

        if (capture) |cap| {
            if (cap.final_norm) |dst| try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), self.d_x_f32);
            if (cap.logits) |dst| try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), self.d_logits);
        }

        // 4. Online hot-expert promotion into VRAM slabs (zero-stall async polls only; sync fallback)
        if (self.cfg.enable_promotion and self.num_slabs > 0) {
            if (self.cfg.async_promotion) {
                stats.promoted += try self.cache.pollAsync();
            } else {
                const limit: usize = if (self.cfg.max_promote_per_token == 0)
                    promote_len
                else
                    @min(promote_len, self.cfg.max_promote_per_token);
                for (promote_queue[0..limit]) |item| {
                    if (try self.promoteExpert(item.slot, item.eid)) {
                        stats.promoted += 1;
                    }
                }
            }
        }
        self.syncSlabTelemetry();

        return stats;
    }
};
