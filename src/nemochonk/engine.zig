//! Pure-Zig CUDA + Hybrid GPU/CPU AVX2 inference engine for NemoChonk-Nano-95B-A7B (`#116`).
//!
//! Exploits Mistral Large 5's `shortcut_moe_pos1 = true` architecture to overlap
//! CPU AVX2 cold MXFP4 expert execution (`CpuMxfp4Pool`) with GPU GDP/Sparse-MQA
//! attention, Shared Expert MLP, and GPU Hot-Cache MXFP4 experts simultaneously!

const std = @import("std");
const log = std.log.scoped(.nemochonk);
const cuda = @import("cuda");
const loader_mod = @import("loader.zig");
const pool_mod = @import("cpu_mxfp4_pool.zig");
const kernels_image: [:0]const u8 = @embedFile("nemochonk_kernel_image");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const Checkpoint = loader_mod.Checkpoint;
const CpuMxfp4Pool = pool_mod.CpuMxfp4Pool;
const ColdJob = pool_mod.ColdJob;

/// Total logical ML5 decoder blocks (`40`).
pub const num_blocks = loader_mod.num_blocks;
/// Number of Gated DeltaProduct (GDP) linear-attention blocks (`32`).
pub const num_gdp_blocks = loader_mod.num_gdp_blocks;
/// Number of NoPE Sparse MQA blocks (`8`).
pub const num_mqa_blocks = loader_mod.num_mqa_blocks;
/// Number of Shortcut Latent MoE blocks (`28`).
pub const num_moe_blocks = loader_mod.num_moe_blocks;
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

/// Configuration for `NemoChonkEngine.init`.
pub const Config = struct {
    /// Hard VRAM ceiling (`22 GiB` default for Hyprland desktop safety).
    vram_ceiling_bytes: u64 = cuda.transfer.default_vram_ceiling_bytes,
    /// Maximum context length for the 8 NoPE MQA F16 KV caches (`2048` = 16 MiB, `16384` = 128 MiB).
    max_ctx: u32 = 4096,
    /// Desired VRAM budget for the dynamic MXFP4 hot-expert slab cache (`0` = all-CPU cold MoE).
    hot_expert_budget_mib: u32 = 13_500,
    /// Number of persistent CPU AVX2 worker threads (`0` = auto `min(cpus - 1, 7)`).
    cpu_threads: usize = 0,
    /// Enable dynamic LRU hot-cache promotion of cold experts into VRAM slabs after each step.
    enable_promotion: bool = true,
    /// Maximum cold experts promoted into VRAM per token (`0` = unlimited until full).
    max_promote_per_token: u32 = 280,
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
};

const SlabOwner = struct {
    moe_slot: u8 = 0,
    expert_id: u16 = 0,
    valid: bool = false,
};

const Kernels = struct {
    wide_read_norm_q8: cuda.Function,
    wide_write: cuda.Function,
    quantize_q8: cuda.Function,
    gemv_q8: cuda.Function,
    gdp_conv_silu: cuda.Function,
    gdp_delta_norm: cuda.Function,
    mqa_attn: cuda.Function,
    router_topk: cuda.Function,
    mxfp4_hot_w1: cuda.Function,
    mxfp4_hot_w2_accum: cuda.Function,
    routed_epilogue_norm_q8: cuda.Function,
    argmax_stage1: cuda.Function,
    argmax_stage2: cuda.Function,
};

/// Pure-Zig Hybrid GPU/CPU inference engine for `NemoChonk-Nano-95B-A7B`.
pub const NemoChonkEngine = struct {
    gpa: Allocator,
    io: std.Io,
    cfg: Config,
    ckpt: Checkpoint,
    module: cuda.Module,
    k: Kernels,
    stream: cuda.Stream,
    cpu_pool: *CpuMxfp4Pool,

    // Recurrent & KV states on GPU
    gdp_conv_state: DevicePtr, // [32 * 16896 * 3] F32 (~6.2 MiB)
    gdp_ssm_state: DevicePtr, // [32 * 24 * 64 * 128] F32 (24.0 MiB)
    mqa_k_cache: DevicePtr, // [8 * max_ctx * 256] F16
    mqa_v_cache: DevicePtr, // [8 * max_ctx * 256] F16

    // Single contiguous scratch buffer for per-token activations (~16 MiB)
    scratch_buf: DevicePtr,
    d_streams: DevicePtr, // [3 * 3072] F32
    d_x_f32: DevicePtr, // [3072] F32
    d_x_q8: DevicePtr, // [12288 / 4] u32 (reused up to 12288 elems)
    d_x_sc: DevicePtr, // [12288 / 32] F32
    d_q_raw: DevicePtr, // [4096] F32 (3072 for GDP, 4096 for MQA)
    d_k_raw: DevicePtr, // [9216] F32
    d_v_raw: DevicePtr, // [4608] F32
    d_gate: DevicePtr, // [1536] F32
    d_decay: DevicePtr, // [24] F32
    d_beta: DevicePtr, // [72] F32
    d_qkv_act: DevicePtr, // [16896] F32
    d_attn_out: DevicePtr, // [4096] F32
    d_mixer_out: DevicePtr, // [3072] F32
    d_ffn_h1: DevicePtr, // [12288] F32 (reused for Dense 12288 and Shared 4096)
    d_shared_out: DevicePtr, // [3072] F32
    d_router_logits: DevicePtr, // [512] F32
    d_top_ids: DevicePtr, // [10] u32
    d_top_weights: DevicePtr, // [10] F32
    d_routed_in: DevicePtr, // [768] F32
    d_routed_in_q8: DevicePtr, // [192] u32
    d_routed_in_sc: DevicePtr, // [24] F32
    d_hot_slabs: DevicePtr, // [10] u32
    d_hot_weights: DevicePtr, // [10] F32
    d_hot_h1: DevicePtr, // [10 * 4096] F32
    d_hot_h1_q8: DevicePtr, // [10 * 1024] u32
    d_hot_h1_sc: DevicePtr, // [10 * 128] F32
    d_gpu_acc: DevicePtr, // [768] F32
    d_cpu_acc: DevicePtr, // [768] F32
    d_routed_out: DevicePtr, // [3072] F32
    d_logits: DevicePtr, // [262144] F32
    d_am_val: DevicePtr, // [256] F32
    d_am_idx: DevicePtr, // [256] u32
    d_best_id: DevicePtr, // [1] u32
    d_best_val: DevicePtr, // [1] F32

    // Contiguous pinned host buffer for zero-overhead router/routed_in/cpu_acc/hot DMA (~8 KiB)
    host_xfer: cuda.memory.HostBuffer,

    // Dynamic VRAM Hot-Expert Slab Cache
    slab_pool: DevicePtr,
    num_slabs: u32,
    slab_map: *[num_moe_blocks][num_experts]u16,
    slab_owners: []SlabOwner,
    slab_last_used: []u64,
    lru_tick: u64 = 0,
    next_free_slab: u32 = 0,
    promote_stage: cuda.memory.HostBuffer, // 3.19 MiB pinned staging buffer for race-free async slab HtoD copies

    // Cumulative telemetry
    total_hot: u64 = 0,
    total_cold: u64 = 0,

    /// Loads checkpoint, compiles/loads NVPTX kernels, allocates states & hot-expert slab cache.
    pub fn init(gpa: Allocator, io: std.Io, model_dir: []const u8, cfg: Config) Error!NemoChonkEngine {
        var ckpt = try Checkpoint.load(gpa, io, model_dir, cfg.vram_ceiling_bytes);
        errdefer ckpt.deinit();

        var jit: cuda.Jit = .{};
        var module = try cuda.Module.loadPtx(kernels_image, &jit);
        errdefer module.unload() catch |err| log.warn("nemochonk module unload failed: {t}", .{err});

        const k = Kernels{
            .wide_read_norm_q8 = try module.function("wideReadNormQ8Kernel"),
            .wide_write = try module.function("wideWriteKernel"),
            .quantize_q8 = try module.function("quantizeQ8Kernel"),
            .gemv_q8 = try module.function("gemvQ8Kernel"),
            .gdp_conv_silu = try module.function("gdpConvSiluKernel"),
            .gdp_delta_norm = try module.function("gdpDeltaNormKernel"),
            .mqa_attn = try module.function("mqaAttnKernel"),
            .router_topk = try module.function("routerTopkKernel"),
            .mxfp4_hot_w1 = try module.function("mxfp4HotW1Kernel"),
            .mxfp4_hot_w2_accum = try module.function("mxfp4HotW2AccumKernel"),
            .routed_epilogue_norm_q8 = try module.function("routedEpilogueNormQ8Kernel"),
            .argmax_stage1 = try module.function("argmaxStage1Kernel"),
            .argmax_stage2 = try module.function("argmaxStage2Kernel"),
        };

        var stream = try cuda.Stream.create(.{ .non_blocking = true });
        errdefer stream.destroy() catch |err| log.warn("nemochonk stream destroy failed: {t}", .{err});

        // Allocate recurrent + KV states
        const gdp_conv_bytes: usize = num_gdp_blocks * 16896 * 3 * 4;
        const gdp_ssm_bytes: usize = num_gdp_blocks * 24 * 64 * 128 * 4;
        const mqa_kv_bytes: usize = num_mqa_blocks * @as(usize, cfg.max_ctx) * 256 * 2;

        const gdp_conv_state = try cuda.memory.alloc(gdp_conv_bytes);
        errdefer cuda.memory.free(gdp_conv_state) catch |err| log.warn("nemochonk gdp_conv free failed: {t}", .{err});
        const gdp_ssm_state = try cuda.memory.alloc(gdp_ssm_bytes);
        errdefer cuda.memory.free(gdp_ssm_state) catch |err| log.warn("nemochonk gdp_ssm free failed: {t}", .{err});
        const mqa_k_cache = try cuda.memory.alloc(mqa_kv_bytes);
        errdefer cuda.memory.free(mqa_k_cache) catch |err| log.warn("nemochonk mqa_k free failed: {t}", .{err});
        const mqa_v_cache = try cuda.memory.alloc(mqa_kv_bytes);
        errdefer cuda.memory.free(mqa_v_cache) catch |err| log.warn("nemochonk mqa_v free failed: {t}", .{err});

        // Plan contiguous scratch buffer
        var off: usize = 0;
        const alloc_off = struct {
            fn f(cur: *usize, bytes: usize) usize {
                const start = cur.*;
                cur.* = (start + bytes + 255) & ~@as(usize, 255);
                return start;
            }
        }.f;

        const o_streams = alloc_off(&off, 3 * dim * 4);
        const o_x_f32 = alloc_off(&off, dim * 4);
        const o_x_q8 = alloc_off(&off, 12288);
        const o_x_sc = alloc_off(&off, (12288 / 32) * 4);
        const o_q_raw = alloc_off(&off, 4096 * 4);
        const o_k_raw = alloc_off(&off, 9216 * 4);
        const o_v_raw = alloc_off(&off, 4608 * 4);
        const o_gate = alloc_off(&off, 1536 * 4);
        const o_decay = alloc_off(&off, 24 * 4);
        const o_beta = alloc_off(&off, 72 * 4);
        const o_qkv_act = alloc_off(&off, 16896 * 4);
        const o_attn_out = alloc_off(&off, 4096 * 4);
        const o_mixer_out = alloc_off(&off, dim * 4);
        const o_ffn_h1 = alloc_off(&off, 12288 * 4);
        const o_shared_out = alloc_off(&off, dim * 4);
        const o_router_logits = alloc_off(&off, 512 * 4);
        const o_top_ids = alloc_off(&off, 10 * 4);
        const o_top_weights = alloc_off(&off, 10 * 4);
        const o_routed_in = alloc_off(&off, 768 * 4);
        const o_routed_in_q8 = alloc_off(&off, 768);
        const o_routed_in_sc = alloc_off(&off, 24 * 4);
        const o_hot_slabs = alloc_off(&off, 10 * 4);
        const o_hot_weights = alloc_off(&off, 10 * 4);
        const o_hot_h1 = alloc_off(&off, 10 * 4096 * 4);
        const o_hot_h1_q8 = alloc_off(&off, 10 * 4096);
        const o_hot_h1_sc = alloc_off(&off, 10 * 128 * 4);
        const o_gpu_acc = alloc_off(&off, 768 * 4);
        const o_cpu_acc = alloc_off(&off, 768 * 4);
        const o_routed_out = alloc_off(&off, dim * 4);
        const o_logits = alloc_off(&off, vocab_size * 4);
        const o_am_val = alloc_off(&off, 256 * 4);
        const o_am_idx = alloc_off(&off, 256 * 4);
        const o_best_id = alloc_off(&off, 4);
        const o_best_val = alloc_off(&off, 4);

        const scratch_buf = try cuda.memory.alloc(off);
        errdefer cuda.memory.free(scratch_buf) catch |err| log.warn("nemochonk scratch free failed: {t}", .{err});

        // Auto-size hot-expert VRAM slab cache strictly under `vram_ceiling_bytes` (with 512 MiB headroom!)
        const mem_info = try cuda.memInfo();
        const used_now = mem_info.total - mem_info.free;
        const headroom: u64 = 512 * 1024 * 1024;
        const max_avail = if (cfg.vram_ceiling_bytes > used_now + headroom)
            cfg.vram_ceiling_bytes - used_now - headroom
        else
            0;
        const want_bytes: u64 = @as(u64, cfg.hot_expert_budget_mib) * 1024 * 1024;
        const slab_bytes_budget = @min(want_bytes, max_avail);
        const max_possible_slabs: u32 = num_moe_blocks * num_experts;
        const num_slabs: u32 = @intCast(@min(max_possible_slabs, slab_bytes_budget / slab_total_bytes));

        const slab_pool: DevicePtr = if (num_slabs > 0)
            try cuda.memory.alloc(@as(usize, num_slabs) * slab_total_bytes)
        else
            0;
        errdefer if (slab_pool != 0) cuda.memory.free(slab_pool) catch |err| log.warn("nemochonk slab_pool free failed: {t}", .{err});

        const slab_map = try gpa.create([num_moe_blocks][num_experts]u16);
        errdefer gpa.destroy(slab_map);
        for (slab_map) |*row| @memset(row, cold_sentinel);

        const slab_owners = try gpa.alloc(SlabOwner, num_slabs);
        errdefer gpa.free(slab_owners);
        @memset(slab_owners, .{});

        const slab_last_used = try gpa.alloc(u64, num_slabs);
        errdefer gpa.free(slab_last_used);
        @memset(slab_last_used, 0);

        const promote_stage = try cuda.memory.allocHost(slab_total_bytes);
        errdefer cuda.memory.freeHost(promote_stage) catch |err| log.warn("nemochonk promote_stage free failed: {t}", .{err});

        const host_xfer = try cuda.memory.allocHost(3 * dim * 4 + 8192);
        errdefer cuda.memory.freeHost(host_xfer) catch |err| log.warn("nemochonk host_xfer free failed: {t}", .{err});

        const cpu_pool = CpuMxfp4Pool.init(gpa, io, cfg.cpu_threads) catch return error.OutOfMemory;
        errdefer cpu_pool.deinit();

        var eng = NemoChonkEngine{
            .gpa = gpa,
            .io = io,
            .cfg = cfg,
            .ckpt = ckpt,
            .module = module,
            .k = k,
            .stream = stream,
            .cpu_pool = cpu_pool,
            .gdp_conv_state = gdp_conv_state,
            .gdp_ssm_state = gdp_ssm_state,
            .mqa_k_cache = mqa_k_cache,
            .mqa_v_cache = mqa_v_cache,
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
            .d_hot_slabs = scratch_buf + o_hot_slabs,
            .d_hot_weights = scratch_buf + o_hot_weights,
            .d_hot_h1 = scratch_buf + o_hot_h1,
            .d_hot_h1_q8 = scratch_buf + o_hot_h1_q8,
            .d_hot_h1_sc = scratch_buf + o_hot_h1_sc,
            .d_gpu_acc = scratch_buf + o_gpu_acc,
            .d_cpu_acc = scratch_buf + o_cpu_acc,
            .d_routed_out = scratch_buf + o_routed_out,
            .d_logits = scratch_buf + o_logits,
            .d_am_val = scratch_buf + o_am_val,
            .d_am_idx = scratch_buf + o_am_idx,
            .d_best_id = scratch_buf + o_best_id,
            .d_best_val = scratch_buf + o_best_val,
            .slab_pool = slab_pool,
            .num_slabs = num_slabs,
            .slab_map = slab_map,
            .slab_owners = slab_owners,
            .slab_last_used = slab_last_used,
            .promote_stage = promote_stage,
            .host_xfer = host_xfer,
        };
        try eng.resetState();

        const final_mem = try cuda.memInfo();
        const final_used_mib = (final_mem.total - final_mem.free) / (1024 * 1024);
        log.info(
            "NemoChonk ready: dense={d} MiB, hot_slabs={d} ({d} MiB, {d:.1}% of 14336 experts), cpu_workers={d}, total_vram={d} MiB",
            .{
                (ckpt.gpu_q8_bytes + ckpt.gpu_f32_bytes) / (1024 * 1024),
                num_slabs,
                (@as(u64, num_slabs) * slab_total_bytes) / (1024 * 1024),
                @as(f64, @floatFromInt(num_slabs)) * 100.0 / @as(f64, num_moe_blocks * num_experts),
                cpu_pool.n_workers,
                final_used_mib,
            },
        );
        return eng;
    }

    /// Releases all GPU buffers, worker threads, and mmap'd checkpoint shards.
    pub fn deinit(self: *NemoChonkEngine) void {
        self.cpu_pool.deinit();
        cuda.memory.freeHost(self.host_xfer) catch |err| log.warn("nemochonk host_xfer free failed: {t}", .{err});
        cuda.memory.freeHost(self.promote_stage) catch |err| log.warn("nemochonk promote_stage free failed: {t}", .{err});
        self.gpa.free(self.slab_last_used);
        self.gpa.free(self.slab_owners);
        self.gpa.destroy(self.slab_map);
        if (self.slab_pool != 0) cuda.memory.free(self.slab_pool) catch |err| log.warn("nemochonk slab_pool free failed: {t}", .{err});
        cuda.memory.free(self.scratch_buf) catch |err| log.warn("nemochonk scratch free failed: {t}", .{err});
        cuda.memory.free(self.mqa_v_cache) catch |err| log.warn("nemochonk mqa_v free failed: {t}", .{err});
        cuda.memory.free(self.mqa_k_cache) catch |err| log.warn("nemochonk mqa_k free failed: {t}", .{err});
        cuda.memory.free(self.gdp_ssm_state) catch |err| log.warn("nemochonk gdp_ssm free failed: {t}", .{err});
        cuda.memory.free(self.gdp_conv_state) catch |err| log.warn("nemochonk gdp_conv free failed: {t}", .{err});
        self.stream.destroy() catch |err| log.warn("nemochonk stream destroy failed: {t}", .{err});
        self.module.unload() catch |err| log.warn("nemochonk module unload failed: {t}", .{err});
        self.ckpt.deinit();
        self.* = undefined;
    }

    /// Zeroes all 32 GDP recurrent/conv states (call before starting a new sequence).
    pub fn resetState(self: *NemoChonkEngine) cuda.Error!void {
        try cuda.memory.memsetD8(self.gdp_conv_state, 0, num_gdp_blocks * 16896 * 3 * 4);
        try cuda.memory.memsetD8(self.gdp_ssm_state, 0, num_gdp_blocks * 24 * 64 * 128 * 4);
    }

    fn launchGemvQ8(self: *NemoChonkEngine, w: DevicePtr, x_q8: DevicePtr, x_sc: DevicePtr, out: DevicePtr, n_rows: u32, k_cols: u32, act_mode: u32) cuda.Error!void {
        const grid_x = (n_rows + 3) / 4;
        try cuda.launch(self.k.gemv_q8, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 128 },
            .stream = self.stream,
        }, .{ w, x_q8, x_sc, out, n_rows, k_cols, act_mode });
    }

    fn launchQuantQ8(self: *NemoChonkEngine, src: DevicePtr, out_q8: DevicePtr, out_sc: DevicePtr, n_elems: u32) cuda.Error!void {
        const grid_x = (n_elems + 255) / 256;
        try cuda.launch(self.k.quantize_q8, .{
            .grid = .{ .x = grid_x },
            .block = .{ .x = 256 },
            .stream = self.stream,
        }, .{ src, out_q8, out_sc, n_elems });
    }

    /// Promotes one cold expert `(moe_slot, expert_id)` from `mmap` into a GPU VRAM slab.
    fn promoteExpert(self: *NemoChonkEngine, moe_slot: u8, expert_id: u16) cuda.Error!bool {
        if (self.num_slabs == 0) return false;
        if (self.slab_map[moe_slot][expert_id] != cold_sentinel) return false;

        var slab_idx: u32 = undefined;
        if (self.next_free_slab < self.num_slabs) {
            slab_idx = self.next_free_slab;
            self.next_free_slab += 1;
        } else {
            // Find least-recently-used slab (linear scan over ~4k slabs = ~3 us on CPU)
            var best_idx: u32 = 0;
            var best_tick: u64 = self.slab_last_used[0];
            for (1..self.num_slabs) |i| {
                if (self.slab_last_used[i] < best_tick) {
                    best_tick = self.slab_last_used[i];
                    best_idx = @intCast(i);
                }
            }
            const old = self.slab_owners[best_idx];
            if (old.valid) self.slab_map[old.moe_slot][old.expert_id] = cold_sentinel;
            slab_idx = best_idx;
        }

        const ptrs = self.ckpt.experts[moe_slot][expert_id];
        const w1q_len: usize = 4096 * 384;
        const w1s_len: usize = 4096 * 24;
        const w2q_len: usize = 768 * 2048;
        const w2s_len: usize = 768 * 128;
        @memcpy(self.promote_stage[0..w1q_len], ptrs.w1_q[0..w1q_len]);
        @memcpy(self.promote_stage[w1q_len..][0..w1s_len], ptrs.w1_s[0..w1s_len]);
        @memcpy(self.promote_stage[w1q_len + w1s_len ..][0..w2q_len], ptrs.w2_q[0..w2q_len]);
        @memcpy(self.promote_stage[w1q_len + w1s_len + w2q_len ..][0..w2s_len], ptrs.w2_s[0..w2s_len]);

        const dst = self.slab_pool + @as(usize, slab_idx) * slab_total_bytes;
        try cuda.memory.copyHtoDAsync(dst, self.promote_stage, self.stream);
        try self.stream.synchronize();

        self.slab_owners[slab_idx] = .{ .moe_slot = moe_slot, .expert_id = expert_id, .valid = true };
        self.slab_last_used[slab_idx] = self.lru_tick;
        self.slab_map[moe_slot][expert_id] = @intCast(slab_idx);
        return true;
    }

    /// Runs one full 40-block forward pass for `token_id` at sequence position `pos`.
    pub fn stepToken(self: *NemoChonkEngine, token_id: u32, pos: u32, capture: ?*Capture) Error!StepStats {
        if (pos >= self.cfg.max_ctx) return error.ContextFull;

        var stats = StepStats{};
        var promote_queue: [num_moe_blocks * 10]struct { slot: u8, eid: u16 } = undefined;
        var promote_len: usize = 0;

        // 1. CPU mmap embedding lookup -> broadcast to all 3 residual streams on GPU (via pinned async copy on `self.stream`)
        var emb: [dim]f32 = undefined;
        self.ckpt.lookupEmbedF32(token_id, &emb);
        const emb_bytes = std.mem.sliceAsBytes(&emb);
        const st_off: usize = 8192;
        @memcpy(self.host_xfer[st_off..][0 .. dim * 4], emb_bytes);
        @memcpy(self.host_xfer[st_off + dim * 4 ..][0 .. dim * 4], emb_bytes);
        @memcpy(self.host_xfer[st_off + 2 * dim * 4 ..][0 .. dim * 4], emb_bytes);
        try cuda.memory.copyHtoDAsync(self.d_streams, self.host_xfer[st_off..][0 .. 3 * dim * 4], self.stream);

        // 2. Run all 40 decoder blocks
        for (self.ckpt.blocks, 0..) |bw, bi| {
            const sp = bw.spec;
            var n_hot: u32 = 0;
            var n_cold: usize = 0;
            var hot_slabs: [10]u32 = undefined;
            var hot_weights: [10]f32 = undefined;

            // --- A. Shortcut MoE Prologue (PRE-attention!) -> dispatch CPU cold experts EARLY ---
            if (sp.ffn == .moe) {
                try cuda.launch(self.k.wide_read_norm_q8, .{
                    .grid = .{ .x = 1 },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{ self.d_streams, bw.moe_ffn.shortcut_read_logit, bw.moe_ffn.shortcut_norm, self.d_x_f32, self.d_x_q8, self.d_x_sc, eps });

                try self.launchGemvQ8(bw.moe_ffn.gate, self.d_x_q8, self.d_x_sc, self.d_router_logits, 512, dim, 0);
                try cuda.launch(self.k.router_topk, .{
                    .grid = .{ .x = 1 },
                    .block = .{ .x = 512 },
                    .stream = self.stream,
                }, .{ self.d_router_logits, bw.moe_ffn.router_biases, self.d_top_ids, self.d_top_weights, routed_scale });
                try self.launchGemvQ8(bw.moe_ffn.down_proj, self.d_x_q8, self.d_x_sc, self.d_routed_in, 768, dim, 0);
                try self.launchQuantQ8(self.d_routed_in, self.d_routed_in_q8, self.d_routed_in_sc, 768);
                // Single contiguous pinned DtoH transfer of (top_ids[10], top_weights[10], routed_in[768])!
                const xfer_u32: [*]u32 = @ptrCast(@alignCast(self.host_xfer.ptr));
                const xfer_f32: [*]f32 = @ptrCast(@alignCast(self.host_xfer.ptr));
                try cuda.memory.copyDtoHAsync(self.host_xfer[0..40], self.d_top_ids, self.stream);
                try cuda.memory.copyDtoHAsync(self.host_xfer[40..80], self.d_top_weights, self.stream);
                try cuda.memory.copyDtoHAsync(self.host_xfer[80 .. 80 + 768 * 4], self.d_routed_in, self.stream);
                try self.stream.synchronize();

                const top_ids: *const [10]u32 = @ptrCast(xfer_u32);
                const top_weights: *const [10]f32 = @ptrCast(xfer_f32 + 10);
                const routed_in: *const [768]f32 = @ptrCast(xfer_f32 + 20);

                if (capture) |cap| {
                    cap.router_ids[sp.moe_slot] = top_ids.*;
                    cap.router_weights[sp.moe_slot] = top_weights.*;
                }

                self.lru_tick += 1;
                var cold_jobs: [10]ColdJob = undefined;
                for (0..10) |ki| {
                    const eid: u16 = @intCast(top_ids[ki]);
                    const wt = top_weights[ki];
                    const slab = self.slab_map[sp.moe_slot][eid];
                    if (slab != cold_sentinel) {
                        self.slab_last_used[slab] = self.lru_tick;
                        hot_slabs[n_hot] = slab;
                        hot_weights[n_hot] = wt;
                        n_hot += 1;
                    } else {
                        const ptrs = self.ckpt.experts[sp.moe_slot][eid];
                        cold_jobs[n_cold] = .{
                            .w1_q = ptrs.w1_q,
                            .w1_s = ptrs.w1_s,
                            .w2_q = ptrs.w2_q,
                            .w2_s = ptrs.w2_s,
                            .weight = wt,
                        };
                        n_cold += 1;
                        if (self.cfg.enable_promotion and promote_len < promote_queue.len) {
                            promote_queue[promote_len] = .{ .slot = sp.moe_slot, .eid = eid };
                            promote_len += 1;
                        }
                    }
                }
                stats.hot_experts += n_hot;
                stats.cold_experts += @intCast(n_cold);
                self.total_hot += n_hot;
                self.total_cold += n_cold;

                // DISPATCH CPU COLD EXPERTS NOW — OVERLAPS WITH ENTIRE ATTENTION + SHARED + HOT!
                if (n_cold > 0) {
                    self.cpu_pool.dispatch(routed_in, cold_jobs[0..n_cold]);
                }
            }

            // --- B. Attention / Mixer (GDP or NoPE Sparse MQA) ---
            try cuda.launch(self.k.wide_read_norm_q8, .{
                .grid = .{ .x = 1 },
                .block = .{ .x = 256 },
                .stream = self.stream,
            }, .{ self.d_streams, bw.attn_read_logit, bw.attn_norm, self.d_x_f32, self.d_x_q8, self.d_x_sc, eps });

            if (sp.mixer == .gdp) {
                try self.launchGemvQ8(bw.gdp.wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, 3072, dim, 0);
                try self.launchGemvQ8(bw.gdp.wk, self.d_x_q8, self.d_x_sc, self.d_k_raw, 9216, dim, 0);
                try self.launchGemvQ8(bw.gdp.wv, self.d_x_q8, self.d_x_sc, self.d_v_raw, 4608, dim, 0);
                try self.launchGemvQ8(bw.gdp.wo_gate, self.d_x_q8, self.d_x_sc, self.d_gate, 1536, dim, 0);
                try self.launchGemvQ8(bw.gdp.w_decay, self.d_x_q8, self.d_x_sc, self.d_decay, 24, dim, 0);
                try self.launchGemvQ8(bw.gdp.w_beta, self.d_x_q8, self.d_x_sc, self.d_beta, 72, dim, 0);

                const conv_ptr = self.gdp_conv_state + @as(usize, sp.mixer_slot) * 16896 * 3 * 4;
                const ssm_ptr = self.gdp_ssm_state + @as(usize, sp.mixer_slot) * 24 * 64 * 128 * 4;

                try cuda.launch(self.k.gdp_conv_silu, .{
                    .grid = .{ .x = 66 },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{ self.d_q_raw, self.d_k_raw, self.d_v_raw, conv_ptr, bw.gdp.conv_w, self.d_qkv_act });

                try cuda.launch(self.k.gdp_delta_norm, .{
                    .grid = .{ .x = 24 },
                    .block = .{ .x = 128 },
                    .stream = self.stream,
                }, .{ self.d_qkv_act, self.d_gate, self.d_decay, self.d_beta, bw.gdp.a_log, bw.gdp.dt_bias, bw.gdp.o_norm, ssm_ptr, self.d_attn_out, eps });

                try self.launchQuantQ8(self.d_attn_out, self.d_x_q8, self.d_x_sc, 1536);
                try self.launchGemvQ8(bw.gdp.wo, self.d_x_q8, self.d_x_sc, self.d_mixer_out, dim, 1536, 0);
            } else {
                try self.launchGemvQ8(bw.mqa.wq, self.d_x_q8, self.d_x_sc, self.d_q_raw, 4096, dim, 0);
                try self.launchGemvQ8(bw.mqa.wk, self.d_x_q8, self.d_x_sc, self.d_k_raw, 256, dim, 0);
                try self.launchGemvQ8(bw.mqa.wv, self.d_x_q8, self.d_x_sc, self.d_v_raw, 256, dim, 0);

                const kv_stride: usize = @as(usize, self.cfg.max_ctx) * 256 * 2;
                const kc_ptr = self.mqa_k_cache + @as(usize, sp.mixer_slot) * kv_stride;
                const vc_ptr = self.mqa_v_cache + @as(usize, sp.mixer_slot) * kv_stride;
                const n_sel: u32 = 0; // dense causal for <= 2048; sparse indexer hooks here for > 2048
                try cuda.launch(self.k.mqa_attn, .{
                    .grid = .{ .x = 16 },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{ self.d_q_raw, self.d_k_raw, self.d_v_raw, kc_ptr, vc_ptr, self.d_top_ids, self.d_attn_out, pos, n_sel });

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
                    .block = .{ .x = 256 },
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
            } else if (sp.ffn == .moe) {
                // Post-attention Shared Expert
                try cuda.launch(self.k.wide_read_norm_q8, .{
                    .grid = .{ .x = 1 },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{ self.d_streams, bw.moe_ffn.ffn_read_logit, bw.moe_ffn.ffn_norm, self.d_x_f32, self.d_x_q8, self.d_x_sc, eps });
                try self.launchGemvQ8(bw.moe_ffn.shared_w1, self.d_x_q8, self.d_x_sc, self.d_ffn_h1, 4096, dim, 1);
                try self.launchQuantQ8(self.d_ffn_h1, self.d_x_q8, self.d_x_sc, 4096);
                try self.launchGemvQ8(bw.moe_ffn.shared_w2, self.d_x_q8, self.d_x_sc, self.d_shared_out, dim, 4096, 0);

                // GPU Hot-Cache MXFP4 experts (still overlapping with CPU cold experts!)
                if (n_hot > 0) {
                    const hs_off: usize = 4096;
                    const hw_off: usize = 4096 + 64;
                    @memcpy(self.host_xfer[hs_off..][0 .. n_hot * 4], std.mem.sliceAsBytes(hot_slabs[0..n_hot]));
                    @memcpy(self.host_xfer[hw_off..][0 .. n_hot * 4], std.mem.sliceAsBytes(hot_weights[0..n_hot]));
                    try cuda.memory.copyHtoDAsync(self.d_hot_slabs, self.host_xfer[hs_off..][0 .. n_hot * 4], self.stream);
                    try cuda.memory.copyHtoDAsync(self.d_hot_weights, self.host_xfer[hw_off..][0 .. n_hot * 4], self.stream);
                    try cuda.launch(self.k.mxfp4_hot_w1, .{
                        .grid = .{ .x = 1024, .y = n_hot },
                        .block = .{ .x = 128 },
                        .stream = self.stream,
                    }, .{ self.slab_pool, self.d_hot_slabs, self.d_routed_in_q8, self.d_routed_in_sc, self.d_hot_h1 });
                    try self.launchQuantQ8(self.d_hot_h1, self.d_hot_h1_q8, self.d_hot_h1_sc, n_hot * 4096);
                    try cuda.launch(self.k.mxfp4_hot_w2_accum, .{
                        .grid = .{ .x = 192 },
                        .block = .{ .x = 128 },
                        .stream = self.stream,
                    }, .{ self.slab_pool, self.d_hot_slabs, self.d_hot_weights, self.d_hot_h1_q8, self.d_hot_h1_sc, self.d_gpu_acc, n_hot });
                }

                // Join CPU cold experts (overlapped across Attention + Shared + GPU Hot!)
                if (n_cold > 0) {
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
                }, .{ self.d_gpu_acc, self.d_cpu_acc, bw.moe_ffn.latent_norm, self.d_x_q8, self.d_x_sc, @as(u32, if (n_hot > 0) 1 else 0), @as(u32, if (n_cold > 0) 1 else 0), eps });
                try self.launchGemvQ8(bw.moe_ffn.up_proj, self.d_x_q8, self.d_x_sc, self.d_routed_out, dim, 768, 0);
                try cuda.launch(self.k.wide_write, .{
                    .grid = .{ .x = 12 },
                    .block = .{ .x = 256 },
                    .stream = self.stream,
                }, .{ self.d_streams, self.d_routed_out, self.d_shared_out, bw.moe_ffn.ffn_write_logit, bw.moe_ffn.ffn_ret_logit, @as(u32, 1) });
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
            .block = .{ .x = 256 },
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

        try self.stream.synchronize();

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

        // 4. Online hot-expert promotion into VRAM slabs (bounded per token)
        if (self.cfg.enable_promotion and self.num_slabs > 0) {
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

        return stats;
    }
};
