//! Elastic MoE Expert VRAM Pool with Zero-Copy PCIe fallback, `128 MiB`-class
//! VRAM slabs, double-stream async promotion (`copy_stream` + 1-step quarantine),
//! and adaptive `auto` multi-policy caching (`W-TinyLFU` / `Decay-LFU` / `LRU` /
//! MTP `token_id -> experts` lookahead) for Qwen4-35B-A3B (`#22`).
//!
//! Key hardware measurements on RTX 3090 (PCIe Gen3 x16):
//! - Zero-Copy PCIe `LDG.E.128` (`cuMemHostAlloc(DEVICEMAP)`): `12.64-12.73 GB/s`
//!   (`98.7 %` of DMA `12.90 GB/s`), `~134 us` per cold expert (`1.625 MiB`),
//!   keeping CUDA Graphs (`phases_graph`) 100 % intact with zero staging buffers.
//! - Slab `cuMemFree` for `8 GiB`: `~50 ms`, immediately visible in `nvidia-smi`.
//! - Qwen4-35B-A3B `W-TinyLFU` hit rates: `99.1 %` at 75 % VRAM (`-4 GiB`),
//!   `96.05 %` at 50 % VRAM (`-8 GiB`), `84.97 %` at 25 % VRAM (`-12 GiB`).

const std = @import("std");
const log = std.log.scoped(.elastic);
const cuda = @import("cuda");
const quant = @import("quant");
const engine = @import("engine");
const weights = @import("weights");
const spec_mod = @import("spec.zig");

const hybrid_cache = engine.hybrid_moe_cache;

/// Quantization format descriptor shared across `HybridMoECache` models (`#125`).
pub const ExpertQuant = hybrid_cache.ExpertQuant;
/// Comptime slab geometry descriptor shared across `HybridMoECache` models (`#125`).
pub const ExpertLayout = hybrid_cache.ExpertLayout;
/// Configurable CPU/GPU cold-expert execution policy (`.silent` / `.balanced` / `.max`, `#125`).
pub const ColdPolicy = hybrid_cache.ColdPolicy;

/// Contribution-Aware Expert Skipping (`#94`, arXiv:2612.18209).
pub const case_skip = @import("case_skip.zig");
/// Expert skipping mode for CASE (`.disabled`, `.cold_pcie_only`, `.always`).
pub const CaseMode = case_skip.CaseMode;
/// Runtime configuration for CASE (`#94`).
pub const CaseConfig = case_skip.CaseConfig;
/// Cumulative CASE skipping telemetry.
pub const CaseStats = case_skip.CaseStats;
/// Speculative MTP Activation-Utility Prefetch & Eviction (`#100`, arXiv:2603.09983).
pub const moe_spac = @import("moe_spac.zig");
/// Runtime configuration for MoE-SpAc (`#100`).
pub const SpacConfig = moe_spac.SpacConfig;
/// Cumulative MoE-SpAc prefetch & eviction-shield telemetry (`#100`).
pub const SpacStats = moe_spac.SpacStats;

/// Pure-CPU cache replacement & dynamic ROI `.auto` controller (`#22`, `#92`, `#101`).
pub const cache_tracker = @import("elastic_cache_tracker.zig");
/// Hybrid GPU hot-cache + CPU AVX2 cold-expert MoE worker pool (`#117`).
pub const cpu_moe = @import("cpu_moe_pool.zig");
/// Cumulative telemetry for hybrid GPU+CPU cold-expert MoE execution (`#117`).
pub const HybridStats = cpu_moe.Stats;
/// Cache replacement policy for elastic MoE expert residency.
pub const Policy = cache_tracker.Policy;
/// Pure-CPU cache policy engine parameterized over MoE dimensions.
pub const CacheTrackerFor = cache_tracker.CacheTrackerFor;

const Allocator = std.mem.Allocator;

const max_inflight: usize = 16;

/// Errors returned by `ElasticExpertPool`.
pub const Error = error{
    OutOfMemory,
    ElasticVramNotEnabled,
    InvalidBudget,
    ThreadSpawnFailed,
} || cuda.Error || weights.arena.ReadFromHeaderError || std.Io.File.OpenError || std.Io.File.ReadPositionalError;

/// Live residency & cache telemetry of `ElasticExpertPool`.
pub const Stats = struct {
    resident_experts: u32,
    total_experts: u32,
    allocated_slabs: u32,
    max_slabs: u32,
    vram_moe_mib: u64,
    host_mirror_mib: u64,
    policy: Policy,
    active_policy: Policy,
    hit_rate: f64,
    total_hits: u64,
    total_misses: u64,
    total_promotions: u64,
    case_mode: CaseMode = .disabled,
    case_skip_rate: f64 = 0.0,
    case_skipped: u64 = 0,
    case_cold_skipped: u64 = 0,
    spac_prefetches_queued: u64 = 0,
    spac_prefetch_hits: u64 = 0,
    spac_eviction_shields: u64 = 0,
    spac_precision: f64 = 0.0,
};

/// Outcome of `ElasticExpertPool.setBudget`.
pub const BudgetResult = struct {
    target_moe_mib: u64,
    actual_moe_mib: u64,
    allocated_slabs: u32,
    resident_experts: u32,
    elapsed_ms: f64,
    policy: Policy,
};

const MatrixKind = enum(u2) { gate = 0, up = 1, down = 2 };

const invalid_slot: u32 = hybrid_cache.invalid_slot;

/// Manages the pinned host mirror, elastic VRAM slabs, device pointer tables
/// (`gpu.weights`), async `.non_blocking` `copy_stream` with 1-step quarantine
/// (`HybridMoECache.QuarantineSwapQueue`), residency slab table
/// (`HybridMoECache.SlabSlotTable`), and adaptive `auto` cache replacement for
/// any MoE `ServeSpec` (`#22`, `#30`, `#125`).
pub fn Pool(comptime Spec: type) type {
    const main_model = Spec.main_model;
    const main_layout = main_model.layout;
    const nl: usize = Spec.n_layers;
    const ne: usize = Spec.n_experts;
    const tk: usize = Spec.top_k;
    const tot_exp: usize = nl * ne;
    const slab_exp: usize = Spec.slab_experts;
    const max_sl: usize = tot_exp / slab_exp;

    const find_helper = struct {
        fn expertBytes(comptime name: []const u8, comptime k: u64, comptime n: u64) usize {
            comptime {
                @setEvalBranchQuota(100_000);
                return @intCast(main_model.profile.find(name).?.format.deviceBytes(k, n));
            }
        }
        fn primaryQuant() ExpertQuant {
            comptime {
                @setEvalBranchQuota(100_000);
                return switch (main_model.profile.find("blk.0.ffn_gate_exps.weight").?.format) {
                    .iq4_xs => .iq4_xs,
                    .q4_k => .q4_k,
                    .nvfp4 => .nvfp4,
                    .f32, .f16, .bf16, .q4_1, .q8_0, .q5_0, .q5_k, .q6_k, .iq4_nl, .g8i8 => .q4_k,
                };
            }
        }
    };
    const gate_b: usize = find_helper.expertBytes("blk.0.ffn_gate_exps.weight", Spec.d_model, Spec.d_ff);
    const up_b: usize = find_helper.expertBytes("blk.0.ffn_up_exps.weight", Spec.d_model, Spec.d_ff);
    const down_b: usize = find_helper.expertBytes("blk.0.ffn_down_exps.weight", Spec.d_ff, Spec.d_model);
    const slot_b: usize = gate_b + up_b + down_b;
    const slab_b: usize = slab_exp * slot_b;
    const mirror_b: usize = tot_exp * slot_b;
    const layout_cfg: ExpertLayout = .{
        .quant = find_helper.primaryQuant(),
        .num_slots = nl,
        .num_experts = ne,
        .expert_bytes = slot_b,
        .slab_experts = slab_exp,
        .priority_slot = null,
        .max_ring_slabs = 0,
        .num_cold_stage_bufs = 0,
        .num_promote_bufs = max_inflight,
    };
    const CoreCacheT: type = hybrid_cache.HybridMoECache(layout_cfg);

    return struct {
        const Self = @This();

        /// Comptime `ExpertLayout` specializing `HybridMoECache` for `Spec`.
        pub const cache_layout: ExpertLayout = layout_cfg;
        /// Unified `HybridMoECache` core specialized for `Spec` (`#125`).
        pub const CoreCache: type = CoreCacheT;
        /// True when compiled with `-Delastic-vram=true` for `Spec.main_model`.
        pub const enabled: bool = main_layout.elastic_placements.len > 0;
        /// Number of backbone MoE layers.
        pub const n_layers: usize = nl;
        /// Number of routed experts per layer.
        pub const n_experts: usize = ne;
        /// Active experts routed per token.
        pub const top_k: usize = tk;
        /// Total routed experts across all layers (`n_layers * n_experts`).
        pub const total_experts: usize = tot_exp;
        /// Experts grouped into one elastic VRAM slab.
        pub const slab_experts: usize = slab_exp;
        /// Maximum number of VRAM slabs required for 100 % residency.
        pub const max_slabs: usize = max_sl;
        /// Byte size of one expert's gate projection matrix.
        pub const gate_expert_bytes: usize = gate_b;
        /// Byte size of one expert's up projection matrix.
        pub const up_expert_bytes: usize = up_b;
        /// Byte size of one expert's down projection matrix.
        pub const down_expert_bytes: usize = down_b;
        /// Total bytes per routed expert slot (`gate + up + down`).
        pub const slot_bytes: usize = slot_b;
        /// Byte size of one VRAM slab (`slab_experts * slot_bytes`).
        pub const slab_bytes: usize = slab_b;
        /// Total pinned host-RAM mirror size covering all routed experts.
        pub const host_mirror_bytes: usize = mirror_b;

        /// Cache tracker specialized to this model's `(n_layers, n_experts)`.
        pub const Tracker = CacheTrackerFor(nl, ne);
        /// MoE-SpAc speculative activation-utility estimator specialized to this model (`#100`).
        pub const Spac = moe_spac.SpecUtilityEstimatorFor(nl, ne, 64, 4, @max(tk, 8));
        /// Hybrid AVX2 CPU cold-expert MoE worker pool specialized to this model (`#117`).
        pub const CpuPool = cpu_moe.Pool(Spec);

        gpa: Allocator,
        io: std.Io,
        main_weights_dev: cuda.DevicePtr,

        /// Full pinned zero-copy host mirror of all routed experts (`mmap` + `hostRegister`, `#155`).
        host_mirror: cuda.memory.MappedHostBuffer,
        host_dev: cuda.DevicePtr,

        /// Elastic VRAM slabs (`0 .. table.allocated_slabs - 1` are live `cuMemAlloc` buffers).
        slabs: [max_sl]cuda.DevicePtr = @splat(0),
        /// Unified grouped-slab residency map & dynamic shrink/grow table (`HybridMoECache`).
        table: CoreCache.SlabSlotTable,
        /// Unified `.non_blocking` async promotion queue with 1-step quarantine (`HybridMoECache`).
        swap_queue: CoreCache.QuarantineSwapQueue,

        /// Host mirror of the `[n_layers][3][n_experts]u64` device pointer tables inside `gpu.weights`.
        host_ptrs: *[nl][3][ne]u64,
        dirty_layer: [nl]bool = @splat(false),

        /// Adaptive multi-policy cache tracker.
        tracker: Tracker = .{},
        /// MoE-SpAc speculative activation-utility estimator (`#100`, heap-allocated once in `init`).
        spac: *Spac,

        /// Opt-in CASE configuration (default `.disabled`, `#94`).
        case_cfg: CaseConfig = .{},
        /// Cumulative CASE skip telemetry decoded from `moe_log`.
        case_stats: CaseStats = .{},
        /// Lazily allocated `[nl][ne]f32` per-expert L2 norm scales in VRAM (`0` when unused).
        case_scales_dev: cuda.DevicePtr = 0,
        /// Reusable zero-alloc staging buffer for the `moe_probs` row-0 CASE control block.
        case_ctrl_buf: [case_skip.control_words]u32 = @splat(0),
        /// Lazily initialized hybrid AVX2 CPU cold-expert worker pool (`#117`).
        cpu_pool: ?*CpuPool = null,
        /// Reusable staging buffer for the `moe_probs[8..15]` hybrid control block (`#117`).
        hybrid_ctrl_buf: [cpu_moe.mailbox.ctrl_words]u32 = @splat(0),

        fn buildPtrTableOffsets() [nl][3]u64 {
            comptime {
                @setEvalBranchQuota(1_000_000);
                var out: [nl][3]u64 = @splat(@splat(0));
                for (main_layout.elastic_placements) |placed| {
                    const p = parseElasticName(placed.tensor.name);
                    out[p.layer][@backingInt(p.kind)] = placed.arena_offset;
                }
                return out;
            }
        }

        /// Loads all elastic MoE expert tensors from `model_path` into a
        /// zero-copy pinned host mirror, allocates `initial_moe_mib` of VRAM slabs,
        /// hydrates them, and uploads the initial `expert_ptrs` tables into `main_weights_dev`.
        pub fn init(
            gpa: Allocator,
            io: std.Io,
            model_path: []const u8,
            header: *const weights.gguf.Header,
            main_weights_dev: cuda.DevicePtr,
            initial_moe_mib: u64,
            policy: Policy,
        ) Error!Self {
            if (comptime !Self.enabled) return error.ElasticVramNotEnabled;

            const t_init0 = std.Io.Clock.awake.now(io);
            var host_mirror = try cuda.memory.MappedHostBuffer.allocPageable(mirror_b);
            errdefer release(host_mirror.deinit());

            // Validate and unpack all elastic MoE expert tensors directly into per-(layer, expert)
            // mirror slots across CPU worker threads (zero tmp_tensor double-copy, parallel page fault).
            const t_unpack0 = std.Io.Clock.awake.now(io);
            {
                const file = try std.Io.Dir.cwd().openFile(io, model_path, .{});
                defer file.close(io);

                const TensorDesc = struct {
                    file_start: u64,
                    layer: usize,
                    mat_off: usize,
                    exp_file_bytes: usize,
                    exp_dev_bytes: usize,
                    row_elems: u64,
                    file_row: usize,
                    dev_row: usize,
                    rows_per_exp: usize,
                    format: @TypeOf(main_layout.elastic_placements[0].tensor.format),
                    verbatim: bool,
                };
                var descs: [main_layout.elastic_placements.len]TensorDesc = undefined;
                for (main_layout.elastic_placements, 0..) |placed, pi| {
                    const want = placed.tensor;
                    const got = header.findTensor(want.name) orelse return error.TensorMissing;
                    if (got.format != want.format) return error.TensorFormatMismatch;
                    if (!std.mem.eql(u64, got.shape, want.shape)) return error.TensorShapeMismatch;
                    if (got.bytes != want.bytes) return error.TensorBytesMismatch;
                    const parsed = parseElasticName(want.name);
                    const exp_dev_bytes: usize = switch (parsed.kind) {
                        .gate => gate_b,
                        .up => up_b,
                        .down => down_b,
                    };
                    const mat_off: usize = switch (parsed.kind) {
                        .gate => 0,
                        .up => gate_b,
                        .down => gate_b + up_b,
                    };
                    const row_elems = want.shape[0];
                    const file_row: usize = @intCast(want.format.bytesFor(row_elems));
                    const dev_row: usize = @intCast(want.format.deviceBytes(row_elems, 1));
                    const exp_file_bytes: usize = @intCast(want.bytes / ne);
                    descs[pi] = .{
                        .file_start = header.data_offset + got.offset,
                        .layer = parsed.layer,
                        .mat_off = mat_off,
                        .exp_file_bytes = exp_file_bytes,
                        .exp_dev_bytes = exp_dev_bytes,
                        .row_elems = row_elems,
                        .file_row = file_row,
                        .dev_row = dev_row,
                        .rows_per_exp = exp_file_bytes / file_row,
                        .format = want.format,
                        .verbatim = want.format.deviceLayout() == .verbatim,
                    };
                }

                const exp_chunk: usize = 32;
                const chunks_per_tensor: usize = (ne + exp_chunk - 1) / exp_chunk;
                const total_tasks: usize = descs.len * chunks_per_tensor;
                const hw = std.Thread.getCpuCount() catch 4;
                const n_threads: usize = @max(@as(usize, 1), @min(total_tasks, @min(hw, 16)));
                const max_exp_file_bytes: usize = blk: {
                    var m: usize = 0;
                    for (descs) |d| if (d.exp_file_bytes > m) {
                        m = d.exp_file_bytes;
                    };
                    break :blk m;
                };

                const Shared = struct {
                    gpa: Allocator,
                    io: std.Io,
                    file: std.Io.File,
                    descs: []const TensorDesc,
                    mirror_bytes: [*]u8,
                    max_exp_file_bytes: usize,
                    next_task: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
                    err_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
                    err_mu: std.Io.Mutex = .init,
                    first_err: ?Error = null,

                    fn recordErr(s: *@This(), err: Error) void {
                        s.err_flag.store(true, .release);
                        s.err_mu.lockUncancelable(s.io);
                        if (s.first_err == null) s.first_err = err;
                        s.err_mu.unlock(s.io);
                    }

                    fn worker(s: *@This()) void {
                        const raw_buf = s.gpa.alloc(u8, s.max_exp_file_bytes) catch {
                            s.recordErr(error.OutOfMemory);
                            return;
                        };
                        defer s.gpa.free(raw_buf);

                        while (!s.err_flag.load(.acquire)) {
                            const tid = s.next_task.fetchAdd(1, .monotonic);
                            if (tid >= total_tasks) break;
                            const pi = tid / chunks_per_tensor;
                            const ci = tid % chunks_per_tensor;
                            const d = s.descs[pi];
                            const e0 = ci * exp_chunk;
                            const e1 = @min(ne, e0 + exp_chunk);
                            for (e0..e1) |e| {
                                const key = d.layer * ne + e;
                                const dst = s.mirror_bytes[key * slot_b + d.mat_off ..][0..d.exp_dev_bytes];
                                const file_off = d.file_start + @as(u64, e) * d.exp_file_bytes;
                                if (d.verbatim) {
                                    const n = s.file.readPositionalAll(s.io, dst, file_off) catch |err| {
                                        s.recordErr(err);
                                        return;
                                    };
                                    if (n != dst.len) {
                                        s.recordErr(error.Truncated);
                                        return;
                                    }
                                } else {
                                    const raw = raw_buf[0..d.exp_file_bytes];
                                    const n = s.file.readPositionalAll(s.io, raw, file_off) catch |err| {
                                        s.recordErr(err);
                                        return;
                                    };
                                    if (n != raw.len) {
                                        s.recordErr(error.Truncated);
                                        return;
                                    }
                                    for (0..d.rows_per_exp) |r| {
                                        quant.unpack.rowToDevice(
                                            d.format,
                                            raw[r * d.file_row ..][0..d.file_row],
                                            dst[r * d.dev_row ..][0..d.dev_row],
                                        );
                                    }
                                }
                            }
                        }
                    }
                };

                var shared: Shared = .{
                    .gpa = gpa,
                    .io = io,
                    .file = file,
                    .descs = &descs,
                    .mirror_bytes = @ptrCast(host_mirror.buf.ptr),
                    .max_exp_file_bytes = max_exp_file_bytes,
                };
                var handles: [16]?std.Thread = @splat(null);
                var spawned: usize = 0;
                for (1..n_threads) |_| {
                    handles[spawned] = std.Thread.spawn(.{}, Shared.worker, .{&shared}) catch null;
                    if (handles[spawned] != null) spawned += 1;
                }
                shared.worker();
                for (handles[0..spawned]) |maybe_h| {
                    if (maybe_h) |h| h.join();
                }
                if (shared.first_err) |err| return err;
            }
            const t_unpack_ms = @as(f64, @floatFromInt(t_unpack0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;

            const t_reg0 = std.Io.Clock.awake.now(io);
            const host_dev = try host_mirror.registerDeviceMap();
            const t_alloc_ms = @as(f64, @floatFromInt(t_reg0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;

            var swap_queue = try CoreCache.QuarantineSwapQueue.init();
            errdefer swap_queue.deinit();

            var table = try CoreCache.SlabSlotTable.init(gpa);
            errdefer table.deinit(gpa);

            const host_ptrs = try gpa.create([nl][3][ne]u64);
            errdefer gpa.destroy(host_ptrs);

            const spac = try gpa.create(Spac);
            errdefer gpa.destroy(spac);
            spac.* = .{ .cfg = if (policy == .moe_spac) SpacConfig.default_enabled else .{} };

            var self: Self = .{
                .gpa = gpa,
                .io = io,
                .main_weights_dev = main_weights_dev,
                .host_mirror = host_mirror,
                .host_dev = host_dev,
                .table = table,
                .swap_queue = swap_queue,
                .host_ptrs = host_ptrs,
                .spac = spac,
                .tracker = .{
                    .policy = policy,
                    .active_policy = if (policy == .auto) .wtinylfu else policy,
                    .resident_mask_synced = true,
                },
            };

            // Point every expert initially to its Zero-Copy host mirror address.
            for (0..nl) |l| {
                for (0..ne) |e| {
                    self.setExpertPtrHost(l, e);
                }
                self.dirty_layer[l] = true;
            }

            // Allocate initial VRAM slabs and hydrate synchronously so the first token is fast.
            const t_hyd0 = std.Io.Clock.awake.now(io);
            const target_slabs = CoreCache.slabsForMib(initial_moe_mib);
            try self.growSlabsSync(target_slabs);
            try self.flushDirtyPtrs(null);
            const t_hyd_ms = @as(f64, @floatFromInt(t_hyd0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;
            const t_tot_ms = @as(f64, @floatFromInt(t_init0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;
            log.info("elastic_moe init: alloc={d:.1}ms unpack={d:.1}ms hydrate={d:.1}ms ({d}/{d} slabs) total={d:.1}ms", .{
                t_alloc_ms,
                t_unpack_ms,
                t_hyd_ms,
                target_slabs,
                max_sl,
                t_tot_ms,
            });
            return self;
        }

        /// Releases all VRAM slabs, async events, copy stream, and the pinned host mirror.
        pub fn deinit(self: *Self) void {
            self.swap_queue.deinit();
            if (self.cpu_pool) |cp| {
                cp.deinit();
                self.cpu_pool = null;
            }
            for (0..self.table.allocated_slabs) |s| {
                if (self.slabs[s] != 0) release(cuda.memory.free(self.slabs[s]));
                self.slabs[s] = 0;
            }
            if (self.case_scales_dev != 0) {
                release(cuda.memory.free(self.case_scales_dev));
                self.case_scales_dev = 0;
            }
            self.table.deinit(self.gpa);
            self.gpa.destroy(self.spac);
            self.gpa.destroy(self.host_ptrs);
            release(self.host_mirror.deinit());
            self.* = undefined;
        }

        fn onShrinkEvict(self: *Self, layer: usize, expert: usize) void {
            self.tracker.setResident(layer, expert, false);
            self.tracker.setWindow(layer, expert, false);
            self.setExpertPtrHost(layer, expert);
            self.dirty_layer[layer] = true;
        }

        /// Dynamically resizes the VRAM expert pool to `target_moe_mib` (in MiB)
        /// (`VramArbiter`-compatible alias for `setBudget`).
        pub fn resizeHotSlabs(
            self: *Self,
            target_moe_mib: u64,
            main_stream: ?cuda.Stream,
            sync_hydrate: bool,
        ) Error!BudgetResult {
            return self.setBudget(target_moe_mib, null, main_stream, sync_hydrate);
        }

        /// Dynamically resizes the VRAM expert pool to `target_moe_mib` (in MiB)
        /// and optionally updates the cache policy.
        /// - **Shrink**: points evicted slab experts to Zero-Copy host mirror,
        ///   synchronizes `main_stream` + `copy_stream`, and calls `cuMemFree`
        ///   (`< 50 ms` for 8 GiB, immediately visible in `nvidia-smi`).
        /// - **Grow**: `cuMemAlloc` new slabs (`~7 ms`), then hydrates them
        ///   synchronously if `sync_hydrate` is true or progressively via `copy_stream`.
        pub fn setBudget(
            self: *Self,
            target_moe_mib: u64,
            new_policy: ?Policy,
            main_stream: ?cuda.Stream,
            sync_hydrate: bool,
        ) Error!BudgetResult {
            const t0 = std.Io.Timestamp.now(self.io, .awake);
            if (new_policy) |p| {
                self.tracker.policy = p;
                if (p != .auto) self.tracker.active_policy = p;
                var sc = self.spac.cfg;
                sc.enabled = (p == .moe_spac);
                self.spac.setConfig(sc);
            }

            // Drain any inflight async copies before changing slab count.
            try self.drainInflight(main_stream);

            const target_slabs = CoreCache.slabsForMib(target_moe_mib);
            if (target_slabs < self.table.allocated_slabs) {
                const old_allocated = self.table.allocated_slabs;
                _ = self.table.shrinkTo(target_slabs, self, onShrinkEvict);

                // Push updated Zero-Copy pointers and wait for all GPU kernels before `cuMemFree`.
                try self.flushDirtyPtrs(main_stream);
                if (main_stream) |ms| try ms.synchronize();
                try self.swap_queue.copy_stream.synchronize();

                for (target_slabs..old_allocated) |s| {
                    if (self.slabs[s] != 0) {
                        try cuda.memory.free(self.slabs[s]);
                        self.slabs[s] = 0;
                    }
                }
            } else if (target_slabs > self.table.allocated_slabs) {
                if (sync_hydrate) {
                    try self.growSlabsSync(target_slabs);
                    try self.flushDirtyPtrs(main_stream);
                } else {
                    // Non-blocking grow: allocate slabs (~7 ms) and push their slots onto `free_slots`
                    // for progressive background hydration on `copy_stream`.
                    for (self.table.allocated_slabs..target_slabs) |s| {
                        self.slabs[s] = try cuda.memory.alloc(slab_b);
                        try self.table.appendGrownSlabSlots(self.gpa, s);
                    }
                    self.table.allocated_slabs = target_slabs;
                }
            }

            const elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(self.io, .awake).toNanoseconds())) / 1e6;
            // Reset dynamic `.auto` window and start warming cleanly under the new slab ceiling.
            if (self.tracker.policy == .auto) {
                const res_frac = @as(f64, @floatFromInt(self.table.allocated_slabs * slab_exp)) / @as(f64, @floatFromInt(tot_exp));
                self.tracker.onBudgetChange(res_frac);
            }
            if (self.cpu_pool) |cp| {
                if (cp.enabled and !self.isFullyResident()) {
                    cp.arm();
                } else {
                    cp.disarm();
                }
            }
            const st = self.stats();
            return .{
                .target_moe_mib = target_moe_mib,
                .actual_moe_mib = st.vram_moe_mib,
                .allocated_slabs = st.allocated_slabs,
                .resident_experts = st.resident_experts,
                .elapsed_ms = elapsed_ms,
                .policy = st.policy,
            };
        }

        /// Called after each decode step (`moe_log` has `[40][max_rows][8]u32`,
        /// `active_rows` rows valid): finalizes ready async promotions, starts
        /// quarantined copies on `copy_stream`, updates the adaptive cache tracker,
        /// queues up to 8 new promotions, and pushes dirty `expert_ptrs` on `main_stream`.
        pub fn onDecodeStep(
            self: *Self,
            moe_log: []const u32,
            max_rows_stride: u32,
            active_rows: u32,
            main_stream: ?cuda.Stream,
        ) Error!void {
            // 1. Finalize any completed async H2D promotions (non-blocking `cuEventQuery`).
            //    Track keys promoted AFTER the GPU ran this step so `moe_log` CASE accounting
            //    classifies them with the residency the GPU actually observed.
            var completed: [max_inflight]hybrid_cache.CompletedSwap = undefined;
            const n_just_promoted = try self.swap_queue.pollCompleted(&completed);
            for (completed[0..n_just_promoted]) |c| {
                const key = c.expert_key;
                const l = key / ne;
                const e = key % ne;
                self.table.assignSlot(key, c.slot_id);
                self.tracker.setResident(l, e, true);
                self.setExpertPtrVram(l, e, c.slot_id);
                self.dirty_layer[l] = true;
            }

            // 2. Start copies for slots that completed their 1-step quarantine (guaranteed race-free!).
            try self.swap_queue.launchQuarantined(&self.slabs, @ptrCast(self.host_mirror.buf.ptr));

            // 3. Update cache tracker from the real routed expert IDs of this step.
            if (self.spac.cfg.enabled) self.spac.advanceStep();
            var queued_this_step: usize = 0;
            const max_queue_per_step: usize = max_inflight;

            for (0..active_rows) |r| {
                for (0..nl) |l| {
                    self.tracker.decayLayer(l);
                    const row_off = (l * max_rows_stride + r) * tk;
                    for (0..tk) |p| {
                        const raw = moe_log[row_off + p];
                        if ((raw & case_skip.moe_log_skip_bit) != 0) {
                            const exp = raw & ~case_skip.moe_log_skip_bit;
                            self.case_stats.total_routed += 1;
                            self.case_stats.total_skipped += 1;
                            const key: u32 = @intCast(l * ne + exp);
                            var was_cold = exp < ne and !self.table.isResident(key);
                            if (!was_cold) {
                                for (completed[0..n_just_promoted]) |pk| {
                                    if (pk.expert_key == key) {
                                        was_cold = true;
                                        break;
                                    }
                                }
                            }
                            if (was_cold) {
                                self.case_stats.cold_skipped += 1;
                            } else {
                                self.case_stats.hot_skipped += 1;
                            }
                            continue;
                        }
                        if (raw >= ne) continue;
                        self.case_stats.total_routed += 1;
                        const decision = self.tracker.planAccess(
                            l,
                            raw,
                            self.table.expert_slot,
                            self.table.hasFreeSlot(),
                            queued_this_step < max_queue_per_step,
                            self.spac,
                        );
                        if (decision) |d| {
                            if (d.promote and queued_this_step < max_queue_per_step) {
                                const key: u32 = @intCast(l * ne + raw);
                                if (self.queuePromotion(key, d.victim)) {
                                    self.tracker.recordPromotion(l, raw, d.victim);
                                    queued_this_step += 1;
                                }
                            }
                        }
                    }
                }
                const res_frac = @as(f64, @floatFromInt(self.table.allocated_slabs * slab_exp)) / @as(f64, @floatFromInt(tot_exp));
                self.tracker.maybeUpdateAuto(res_frac);
            }

            // 4. Push any modified layer pointer tables to `gpu.weights` asynchronously on `main_stream`.
            try self.flushDirtyPtrs(main_stream);
        }

        /// True when all slabs are allocated, all experts are resident in VRAM, and no
        /// async H2D promotions are inflight (decode steps can skip `readMoeLog` DtoH).
        pub fn isFullyResident(self: *const Self) bool {
            return self.table.isFullyResident(self.swap_queue.hasActive());
        }

        /// Configures opt-in CASE (Contribution-Aware Expert Skipping, `#94`) on GPU
        /// by writing the 32-byte control block to row 0 of `moe_probs` (`moe_probs_dev`).
        /// Lazily calibrates per-expert L2 weight scales when `cfg.use_weight_scales == true`.
        pub fn setCaseConfig(
            self: *Self,
            cfg: CaseConfig,
            moe_probs_dev: cuda.DevicePtr,
            stream: ?cuda.Stream,
        ) Error!void {
            if (cfg.isEnabled() and cfg.use_weight_scales and self.case_scales_dev == 0) {
                try self.calibrateCaseScales();
            }
            const scales_ptr: u64 = if (cfg.use_weight_scales) self.case_scales_dev else 0;
            self.case_ctrl_buf = cfg.encodeControlBlock(self.host_dev, self.host_dev + mirror_b, scales_ptr);
            const bytes = std.mem.asBytes(&self.case_ctrl_buf);
            if (stream) |st| {
                try cuda.memory.copyHtoDAsync(moe_probs_dev, bytes, st);
            } else {
                try cuda.memory.copyHtoD(moe_probs_dev, bytes);
            }
            self.case_cfg = cfg;
        }

        /// Tallies CASE skip telemetry from a raw `moe_log` snapshot without running
        /// cache eviction (useful when evaluating `.always` mode at 100 % VRAM).
        pub fn observeCaseMoeLog(
            self: *Self,
            moe_log: []const u32,
            max_rows_stride: u32,
            active_rows: u32,
        ) void {
            for (0..active_rows) |r| {
                for (0..nl) |l| {
                    const row_off = (l * max_rows_stride + r) * tk;
                    for (0..tk) |p| {
                        const raw = moe_log[row_off + p];
                        if ((raw & case_skip.moe_log_skip_bit) != 0) {
                            const exp = raw & ~case_skip.moe_log_skip_bit;
                            self.case_stats.total_routed += 1;
                            self.case_stats.total_skipped += 1;
                            if (exp < ne and !self.table.isResident(@intCast(l * ne + exp))) {
                                self.case_stats.cold_skipped += 1;
                            } else {
                                self.case_stats.hot_skipped += 1;
                            }
                        } else if (raw < ne) {
                            self.case_stats.total_routed += 1;
                        }
                    }
                }
            }
        }

        /// Returns cumulative CASE routing/skip telemetry.
        pub fn caseStats(self: *const Self) CaseStats {
            return self.case_stats;
        }

        /// Resets cumulative CASE telemetry counters.
        pub fn resetCaseStats(self: *Self) void {
            self.case_stats.reset();
        }

        /// Configures cold-expert CPU/GPU execution using the shared `HybridMoECache`
        /// `ColdPolicy` (`.silent` = 0 CPU threads / pure Zero-Copy PCIe, `.balanced` / `.max` =
        /// AVX2 worker pool sized via `resolveWorkerCount`, `#125`).
        pub fn setColdPolicy(
            self: *Self,
            policy: ColdPolicy,
            override_workers: usize,
            moe_probs_dev: cuda.DevicePtr,
            stream: ?cuda.Stream,
        ) Error!void {
            const workers = hybrid_cache.resolveWorkerCount(policy, override_workers);
            try self.setHybridCpuMoe(workers > 0, workers, moe_probs_dev, stream);
        }

        /// Enables or disables Hybrid GPU+CPU AVX2 cold-expert MoE execution (`#117`).
        /// Lazily spawns the persistent worker pool on first enable, writes the
        /// `moe_probs[8..15]` device control block, and parks workers at `0 %` CPU
        /// whenever disabled or at 100 % VRAM residency.
        pub fn setHybridCpuMoe(
            self: *Self,
            enable: bool,
            n_workers: usize,
            moe_probs_dev: cuda.DevicePtr,
            stream: ?cuda.Stream,
        ) Error!void {
            const hm = cpu_moe.mailbox;
            var newly_created = false;
            if (enable and self.cpu_pool == null) {
                const workers = if (n_workers == 0) cpu_moe.default_workers else n_workers;
                self.cpu_pool = try CpuPool.init(self.gpa, self.io, @ptrCast(self.host_mirror.buf.ptr), workers);
                newly_created = true;
            }
            const cp = self.cpu_pool orelse {
                self.hybrid_ctrl_buf = @splat(0);
                const ctrl_dev = moe_probs_dev + hm.ctrl_word_offset * @sizeOf(u32);
                const zero_wait: [1]u32 = .{0};
                if (stream) |st| {
                    try cuda.memory.copyHtoDAsync(ctrl_dev, std.mem.asBytes(&self.hybrid_ctrl_buf), st);
                    try cuda.memory.copyHtoDAsync(moe_probs_dev + hm.sync_wait_seq_word * @sizeOf(u32), std.mem.asBytes(&zero_wait), st);
                } else {
                    try cuda.memory.copyHtoD(ctrl_dev, std.mem.asBytes(&self.hybrid_ctrl_buf));
                    try cuda.memory.copyHtoD(moe_probs_dev + hm.sync_wait_seq_word * @sizeOf(u32), std.mem.asBytes(&zero_wait));
                }
                return;
            };

            cp.enabled = enable;
            self.hybrid_ctrl_buf = cp.encodeControl(enable, self.host_dev, self.host_dev + mirror_b);
            const ctrl_dev = moe_probs_dev + hm.ctrl_word_offset * @sizeOf(u32);
            if (newly_created) {
                const zero_sync: [5]u32 = @splat(0);
                if (stream) |st| {
                    try cuda.memory.copyHtoDAsync(moe_probs_dev + hm.sync_wait_seq_word * @sizeOf(u32), std.mem.asBytes(&zero_sync), st);
                } else {
                    try cuda.memory.copyHtoD(moe_probs_dev + hm.sync_wait_seq_word * @sizeOf(u32), std.mem.asBytes(&zero_sync));
                }
            } else if (!enable) {
                const zero_wait: [1]u32 = .{0};
                if (stream) |st| {
                    try cuda.memory.copyHtoDAsync(moe_probs_dev + hm.sync_wait_seq_word * @sizeOf(u32), std.mem.asBytes(&zero_wait), st);
                } else {
                    try cuda.memory.copyHtoD(moe_probs_dev + hm.sync_wait_seq_word * @sizeOf(u32), std.mem.asBytes(&zero_wait));
                }
            }
            if (stream) |st| {
                try cuda.memory.copyHtoDAsync(ctrl_dev, std.mem.asBytes(&self.hybrid_ctrl_buf), st);
            } else {
                try cuda.memory.copyHtoD(ctrl_dev, std.mem.asBytes(&self.hybrid_ctrl_buf));
            }
            if (enable and !self.isFullyResident()) {
                cp.arm();
            } else {
                cp.disarm();
            }
        }

        /// Wakes parked CPU cold-expert workers right before a GPU decode step when
        /// hybrid mode is active and VRAM is partially resident (`~1 ns` fast path).
        pub inline fn armHybridIfActive(self: *Self) void {
            if (self.cpu_pool) |cp| {
                if (cp.enabled and !self.isFullyResident()) cp.arm();
            }
        }

        /// Returns cumulative hybrid CPU-MoE telemetry, or `null` if never initialized.
        pub fn hybridStats(self: *const Self) ?HybridStats {
            if (self.cpu_pool) |cp| return cp.stats();
            return null;
        }

        /// Resets cumulative hybrid CPU-MoE telemetry counters.
        pub fn resetHybridStats(self: *Self) void {
            if (self.cpu_pool) |cp| cp.resetStats();
        }

        /// Configures opt-in MoE-SpAc speculative activation-utility prefetch & eviction (`#100`).
        /// 100 % lossless & bit-exact: only alters VRAM vs host residency, never expert outputs.
        pub fn enableSpac(self: *Self, cfg: SpacConfig) void {
            self.spac.setConfig(cfg);
        }

        /// Returns cumulative MoE-SpAc prefetch & eviction-shield telemetry (`#100`).
        pub fn spacStats(self: *const Self) SpacStats {
            return self.spac.stats;
        }

        /// Resets MoE-SpAc telemetry counters (preserving learned `TokenExpertTable` profiles).
        pub fn resetSpacStats(self: *Self) void {
            self.spac.stats.reset();
        }

        /// Resets cache hit/miss/promotion counters for clean per-benchmark windows.
        pub fn resetTrackerStats(self: *Self) void {
            self.tracker.total_hits = 0;
            self.tracker.total_misses = 0;
            self.tracker.total_promotions = 0;
        }

        /// Feeds observed `(token_id, layer, routed_experts)` rows from `moe_log` into the
        /// MoE-SpAc `TokenExpertTable` (`#100`). Zero heap allocations.
        pub fn observeTokenStep(
            self: *Self,
            token_ids: []const u32,
            moe_log: []const u32,
            max_rows_stride: u32,
            active_rows: u32,
        ) void {
            const rows = @min(@as(usize, active_rows), token_ids.len);
            var routed_buf: [tk]u32 = undefined;
            for (0..rows) |r| {
                const tok_id = token_ids[r];
                for (0..nl) |l| {
                    const row_off = (l * max_rows_stride + r) * tk;
                    var n_valid: usize = 0;
                    for (0..tk) |p| {
                        const raw = moe_log[row_off + p];
                        const exp = raw & ~case_skip.moe_log_skip_bit;
                        if (exp < ne) {
                            routed_buf[n_valid] = exp;
                            n_valid += 1;
                        }
                    }
                    if (n_valid > 0) self.spac.observeStep(tok_id, l, routed_buf[0..n_valid]);
                }
            }
        }

        /// Runs `onDecodeStep` and records `(token_id -> routed_experts)` profiles into
        /// MoE-SpAc when enabled (`#100`).
        pub fn onDecodeStepWithTokens(
            self: *Self,
            token_ids: []const u32,
            moe_log: []const u32,
            max_rows_stride: u32,
            active_rows: u32,
            main_stream: ?cuda.Stream,
        ) Error!void {
            try self.onDecodeStep(moe_log, max_rows_stride, active_rows, main_stream);
            if (self.spac.cfg.enabled) {
                self.observeTokenStep(token_ids, moe_log, max_rows_stride, active_rows);
            }
        }

        /// Processes upcoming MTP speculative `draft_tokens` (`d_1..d_K`) and `draft_probs`,
        /// updating O(1) eviction shielding and asynchronously staging the highest-utility
        /// cold experts over `copy_stream` via the race-free 1-step quarantine pipeline (`#100`).
        /// Returns the number of speculative prefetches queued. Zero heap allocations.
        pub fn onMtpDraftLookahead(
            self: *Self,
            draft_tokens: []const u32,
            draft_probs: []const f32,
            main_stream: ?cuda.Stream,
        ) Error!usize {
            if (!self.spac.cfg.enabled or self.isFullyResident() or draft_tokens.len == 0) return 0;

            var cands: [max_inflight]moe_spac.PrefetchCandidate = undefined;
            const n_cands = self.spac.predictDraftExperts(
                draft_tokens,
                draft_probs,
                &self.tracker.scores,
                &self.tracker.layer_weight,
                self.table.expert_slot,
                invalid_slot,
                &cands,
            );
            if (n_cands == 0) return 0;

            var inflight_active: usize = self.swap_queue.activeCount();

            var spec_queued: usize = 0;
            for (cands[0..n_cands]) |c| {
                if (!self.spac.canIssueSpecPrefetch(c.spec_prob, c.expected_utility, inflight_active, spec_queued)) {
                    self.spac.recordPrefetchGated();
                    continue;
                }
                const key = c.key(ne);
                const victim: ?u32 = if (self.table.hasFreeSlot()) null else blk: {
                    const res_words = self.tracker.resident_mask[c.layer];
                    const hist_freq = self.tracker.scores[key] / @max(self.tracker.layer_weight[c.layer], 1e-12);
                    break :blk self.spac.selectPrefetchVictim(
                        c.layer,
                        c.spec_prob,
                        hist_freq,
                        &res_words,
                        &self.tracker.scores,
                        self.tracker.layer_weight[c.layer],
                    ) orelse {
                        self.spac.recordPrefetchGated();
                        continue;
                    };
                };

                if (self.queuePromotion(key, victim)) {
                    if (victim) |v| self.tracker.setWindow(c.layer, v % ne, false);
                    self.tracker.setWindow(c.layer, c.expert, true);
                    self.tracker.total_promotions += 1;
                    self.spac.recordPrefetchQueued(key);
                    inflight_active += 1;
                    spec_queued += 1;
                }
            }

            if (spec_queued > 0) try self.flushDirtyPtrs(main_stream);
            return spec_queued;
        }

        /// Returns current residency, VRAM footprint, and cache hit-rate statistics.
        pub fn stats(self: *const Self) Stats {
            const res = self.table.residentCount();
            const tot = self.tracker.total_hits + self.tracker.total_misses;
            const hr: f64 = if (tot > 0) @as(f64, @floatFromInt(self.tracker.total_hits)) / @as(f64, @floatFromInt(tot)) else 1.0;
            return .{
                .resident_experts = res,
                .total_experts = tot_exp,
                .allocated_slabs = self.table.allocated_slabs,
                .max_slabs = max_sl,
                .vram_moe_mib = (@as(u64, self.table.allocated_slabs) * slab_b) >> 20,
                .host_mirror_mib = mirror_b >> 20,
                .policy = self.tracker.policy,
                .active_policy = self.tracker.active_policy,
                .hit_rate = hr,
                .total_hits = self.tracker.total_hits,
                .total_misses = self.tracker.total_misses,
                .total_promotions = self.tracker.total_promotions,
                .case_mode = self.case_cfg.mode,
                .case_skip_rate = self.case_stats.skipRate(),
                .case_skipped = self.case_stats.total_skipped,
                .case_cold_skipped = self.case_stats.cold_skipped,
                .spac_prefetches_queued = self.spac.stats.spec_prefetches_queued,
                .spac_prefetch_hits = self.spac.stats.spec_prefetch_hits,
                .spac_eviction_shields = self.spac.stats.eviction_shields,
                .spac_precision = self.spac.stats.precision(),
            };
        }

        // ---- Internal Helpers ---------------------------------------------------

        fn calibrateCaseScales(self: *Self) Error!void {
            const down_fmt = comptime blk: {
                @setEvalBranchQuota(100_000);
                break :blk main_model.profile.find("blk.0.ffn_down_exps.weight").?.format;
            };
            const scales_host = try self.gpa.alloc(f32, tot_exp);
            defer self.gpa.free(scales_host);

            const mirror_bytes: [*]const u8 = @ptrCast(self.host_mirror.buf.ptr);
            for (0..nl) |l| {
                const layer_slice = scales_host[l * ne ..][0..ne];
                for (0..ne) |e| {
                    if (comptime down_fmt == .q4_k) {
                        const key = l * ne + e;
                        const down_off = key * slot_b + gate_b + up_b;
                        layer_slice[e] = case_skip.calibrateDownScaleQ4K(
                            mirror_bytes[down_off..][0..down_b],
                            Spec.d_model,
                            Spec.d_ff,
                            4,
                        );
                    } else {
                        layer_slice[e] = 1.0;
                    }
                }
                case_skip.normalizeLayerScales(layer_slice);
            }

            const dev = try cuda.memory.alloc(tot_exp * @sizeOf(f32));
            errdefer release(cuda.memory.free(dev));
            try cuda.memory.copyHtoD(dev, std.mem.sliceAsBytes(scales_host));
            self.case_scales_dev = dev;
        }

        fn queuePromotion(self: *Self, expert_key: u32, victim_key: ?u32) bool {
            if (self.swap_queue.isExpertInflight(expert_key) or !self.swap_queue.hasFreeSlot()) return false;

            if (self.table.popFreeSlot()) |free_sid| {
                const dec = CoreCache.decodeSlot(free_sid);
                const dst = self.slabs[dec.slab] + @as(u64, dec.sub) * slot_b;
                const src_ptr: [*]const u8 = @as([*]const u8, @ptrCast(self.host_mirror.buf.ptr)) + @as(usize, expert_key) * slot_b;
                const ok = self.swap_queue.enqueueImmediate(expert_key, free_sid, dst, src_ptr[0..slot_b]) catch |err| {
                    log.warn("elastic_moe enqueueImmediate failed: {t}", .{err});
                    self.table.pushFreeSlot(self.gpa, free_sid) catch |aerr| log.warn("elastic_moe free_slots restore failed: {t}", .{aerr});
                    return false;
                };
                if (!ok) {
                    self.table.pushFreeSlot(self.gpa, free_sid) catch |aerr| log.warn("elastic_moe free_slots restore failed: {t}", .{aerr});
                    return false;
                }
                return true;
            }

            const vic = victim_key orelse return false;
            const vic_sid = self.table.evictKey(vic) orelse return false;

            // Demote victim to Zero-Copy NOW and place `vic_sid` into 1-step quarantine
            // so `copy_stream` only overwrites it after the current decode step finishes.
            const vl = vic / ne;
            const ve = vic % ne;
            self.tracker.setResident(vl, ve, false);
            self.setExpertPtrHost(vl, ve);
            self.dirty_layer[vl] = true;
            return self.swap_queue.enqueueQuarantined(expert_key, vic_sid);
        }

        fn drainInflight(self: *Self, main_stream: ?cuda.Stream) Error!void {
            var completed: [max_inflight]hybrid_cache.CompletedSwap = undefined;
            var cancelled: [max_inflight]u32 = undefined;
            const res = try self.swap_queue.drain(main_stream, &completed, &cancelled);
            for (cancelled[0..res.cancelled]) |sid| {
                try self.table.pushFreeSlot(self.gpa, sid);
            }
            for (completed[0..res.completed]) |c| {
                const key = c.expert_key;
                const l = key / ne;
                const e = key % ne;
                self.table.assignSlot(key, c.slot_id);
                self.tracker.setResident(l, e, true);
                self.setExpertPtrVram(l, e, c.slot_id);
                self.dirty_layer[l] = true;
            }
        }

        fn growSlabsSync(self: *Self, target_slabs: u32) Error!void {
            if (target_slabs <= self.table.allocated_slabs) return;
            const start_slab = self.table.allocated_slabs;
            for (start_slab..target_slabs) |s| {
                self.slabs[s] = try cuda.memory.alloc(slab_b);
                self.table.allocated_slabs = @intCast(s + 1);
            }

            // Fill newly allocated slabs evenly across all layers (cold experts -> VRAM).
            const mirror_bytes: [*]const u8 = @ptrCast(self.host_mirror.buf.ptr);
            var next_slab: usize = start_slab;
            var next_sub: usize = 0;

            outer: for (0..ne) |e| {
                for (0..nl) |l| {
                    const key: u32 = @intCast(l * ne + e);
                    if (self.table.isResident(key)) continue;
                    if (next_slab >= target_slabs) break :outer;
                    const sid = CoreCache.encodeSlot(next_slab, next_sub);
                    const dst = self.slabs[next_slab] + @as(u64, next_sub) * slot_b;
                    const src = mirror_bytes[@as(usize, key) * slot_b ..][0..slot_b];
                    try cuda.memory.copyHtoDAsync(dst, src, self.swap_queue.copy_stream);
                    self.table.assignSlot(key, sid);
                    self.tracker.setResident(l, e, true);
                    self.setExpertPtrVram(l, e, sid);
                    self.dirty_layer[l] = true;
                    next_sub += 1;
                    if (next_sub == slab_exp) {
                        next_sub = 0;
                        next_slab += 1;
                    }
                }
            }
            try self.swap_queue.copy_stream.synchronize();
        }

        fn setExpertPtrHost(self: *Self, layer: usize, expert: usize) void {
            const key = layer * ne + expert;
            const base = self.host_dev + @as(u64, key) * slot_b;
            self.host_ptrs[layer][0][expert] = base;
            self.host_ptrs[layer][1][expert] = base + gate_b;
            self.host_ptrs[layer][2][expert] = base + gate_b + up_b;
        }

        fn setExpertPtrVram(self: *Self, layer: usize, expert: usize, sid: u32) void {
            const dec = CoreCache.decodeSlot(sid);
            const base = self.slabs[dec.slab] + @as(u64, dec.sub) * slot_b;
            self.host_ptrs[layer][0][expert] = base;
            self.host_ptrs[layer][1][expert] = base + gate_b;
            self.host_ptrs[layer][2][expert] = base + gate_b + up_b;
        }

        fn flushDirtyPtrs(self: *Self, stream: ?cuda.Stream) Error!void {
            const offsets = comptime buildPtrTableOffsets();
            for (0..nl) |l| {
                if (!self.dirty_layer[l]) continue;
                for (0..3) |k| {
                    const dev_dst = self.main_weights_dev + offsets[l][k];
                    const src = std.mem.sliceAsBytes(&self.host_ptrs[l][k]);
                    if (stream) |st| {
                        try cuda.memory.copyHtoDAsync(dev_dst, src, st);
                    } else {
                        try cuda.memory.copyHtoD(dev_dst, src);
                    }
                }
                self.dirty_layer[l] = false;
            }
        }
    };
}

/// Default `ElasticExpertPool` specialization (`spec.default`, Qwen4-35B-A3B).
pub const ElasticExpertPool: type = Pool(spec_mod.default);
/// Default `CacheTracker` specialization (`spec.default`).
pub const CacheTracker: type = ElasticExpertPool.Tracker;
/// True when the default model is compiled with `-Delastic-vram=true`.
pub const enabled: bool = ElasticExpertPool.enabled;
/// Number of MoE layers in the default model.
pub const n_layers: usize = ElasticExpertPool.n_layers;
/// Number of routed experts per layer in the default model.
pub const n_experts: usize = ElasticExpertPool.n_experts;
/// Active routed experts per token in the default model.
pub const top_k: usize = ElasticExpertPool.top_k;
/// Total routed experts across all layers in the default model.
pub const total_experts: usize = ElasticExpertPool.total_experts;
/// Experts per elastic VRAM slab in the default model.
pub const slab_experts: usize = ElasticExpertPool.slab_experts;
/// Maximum elastic VRAM slabs for 100 % residency in the default model.
pub const max_slabs: usize = ElasticExpertPool.max_slabs;
/// Byte size of one expert's gate matrix in the default model.
pub const gate_expert_bytes: usize = ElasticExpertPool.gate_expert_bytes;
/// Byte size of one expert's up matrix in the default model.
pub const up_expert_bytes: usize = ElasticExpertPool.up_expert_bytes;
/// Byte size of one expert's down matrix in the default model.
pub const down_expert_bytes: usize = ElasticExpertPool.down_expert_bytes;
/// Total bytes per routed expert slot in the default model.
pub const slot_bytes: usize = ElasticExpertPool.slot_bytes;
/// Byte size of one VRAM slab in the default model.
pub const slab_bytes: usize = ElasticExpertPool.slab_bytes;
/// Total pinned host-RAM mirror bytes for the default model.
pub const host_mirror_bytes: usize = ElasticExpertPool.host_mirror_bytes;

const ParsedElastic = struct { layer: usize, kind: MatrixKind };

fn parseElasticName(name: []const u8) ParsedElastic {
    // Format: `blk.<L>.ffn_<gate|up|down>_exps.weight`
    std.debug.assert(std.mem.startsWith(u8, name, "blk."));
    const rest = name["blk.".len..];
    const dot = std.mem.findScalar(u8, rest, '.').?;
    const layer = std.fmt.parseInt(usize, rest[0..dot], 10) catch |err|
        std.debug.panic("invalid elastic tensor layer index in {s}: {t}", .{ name, err });
    const tail = rest[dot + 1 ..];
    const kind: MatrixKind = if (std.mem.startsWith(u8, tail, "ffn_gate_exps"))
        .gate
    else if (std.mem.startsWith(u8, tail, "ffn_up_exps"))
        .up
    else if (std.mem.startsWith(u8, tail, "ffn_down_exps"))
        .down
    else
        unreachable;
    return .{ .layer = layer, .kind = kind };
}

fn release(result: cuda.Error!void) void {
    result catch |err| log.err("CUDA cleanup failed: {t}", .{err});
}

test "ElasticExpertPool geometry and CacheTracker policies" {
    try std.testing.expectEqual(@as(usize, 1664 * 1024), slot_bytes);
    try std.testing.expectEqual(@as(usize, 160), max_slabs);
    try std.testing.expectEqual(Policy.auto, Policy.parse("auto").?);
    try std.testing.expectEqual(Policy.wtinylfu, Policy.parse("wtinylfu").?);
    try std.testing.expectEqual(Policy.decay_lfu, Policy.parse("decay_lfu").?);

    // Exercise W-TinyLFU & Decay-LFU eviction decisions on CPU without GPU.
    var tracker: CacheTracker = .{ .policy = .wtinylfu, .active_policy = .wtinylfu };
    var res_map: [total_experts]u32 = @splat(invalid_slot);
    // Mark experts 0..3 of layer 0 as resident.
    for (0..4) |e| {
        res_map[e] = @intCast(e);
        tracker.setResident(0, e, true);
        _ = tracker.recordAccess(0, @intCast(e), &res_map, false);
    }
    // Verify lazy exponential decay renormalization keeps relative score ordering exact (#92).
    for (0..6000) |_| tracker.decayLayer(0);
    try std.testing.expect(tracker.layer_weight[0] >= 1.0 and tracker.layer_weight[0] <= 1.0e18);
    // Cold miss on expert 10 should trigger promotion + eviction of one resident expert.
    const dec = tracker.recordAccess(0, 10, &res_map, false);
    try std.testing.expect(dec != null and dec.?.promote and dec.?.victim != null);
    try std.testing.expectEqual(@as(u64, 4), tracker.total_hits);
    try std.testing.expectEqual(@as(u64, 1), tracker.total_misses);
}

test "ElasticExpertPool CASE integration with CacheTracker residency" {
    _ = case_skip;

    var res_map: [total_experts]u32 = @splat(invalid_slot);
    // Experts 0, 1, 2, 5 are hot in VRAM; experts 3, 4, 6, 7 are cold on PCIe.
    for ([_]usize{ 0, 1, 2, 5 }) |e| res_map[e] = @intCast(e);

    const routed = [top_k]u32{ 0, 3, 1, 4, 2, 6, 5, 7 };
    const probs = [top_k]f32{ 0.34, 0.22, 0.14, 0.09, 0.07, 0.06, 0.05, 0.03 };
    var is_cold: [top_k]bool = undefined;
    for (0..top_k) |i| is_cold[i] = (res_map[routed[i]] == invalid_slot);

    const dec = case_skip.evaluateToken(top_k, CaseConfig.cold_pcie_default, &routed, &probs, &is_cold, null);
    // Hot experts 0, 1, 2, 5 MUST be kept; cold high-contrib expert 3 (0.22) and 4 (0.09 >= 0.08) MUST be kept;
    // cold low-contrib experts 6 (0.06 < 0.08) and 7 (0.03 < 0.08) MUST be skipped.
    try std.testing.expectEqual(@as(u8, 6), dec.kept_count);
    try std.testing.expectEqual(@as(u8, 2), dec.skipped_count);
    try std.testing.expectEqual(case_skip.skip_sentinel, dec.out_ids[5]);
    try std.testing.expectEqual(case_skip.skip_sentinel, dec.out_ids[7]);
    // Hot expert 5 (pick 6, prob 0.05 < 0.08) MUST NOT be skipped!
    try std.testing.expectEqual(@as(u32, 5), dec.out_ids[6]);

    var sum_w: f32 = 0.0;
    for (dec.out_weights) |w| sum_w += w;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_w, 1e-6);
}

test "ElasticExpertPool MoE-SpAc policy wiring and CacheTracker shielding" {
    _ = cache_tracker;
    _ = moe_spac;
    try std.testing.expectEqual(Policy.moe_spac, Policy.parse("moe_spac").?);
    try std.testing.expectEqualStrings("moe_spac", Policy.moe_spac.asStr());

    const SmallTracker = CacheTrackerFor(2, 16);
    const SmallSpac = moe_spac.SpecUtilityEstimatorFor(2, 16, 8, 4, 4);
    var tracker: SmallTracker = .{ .policy = .moe_spac, .active_policy = .moe_spac };
    var spac: SmallSpac = .{ .cfg = SpacConfig.default_enabled };

    var res_map: [32]u32 = @splat(invalid_slot);
    // Experts 0, 1, 2, 3 resident on layer 0; expert 1 has lowest historical score (1 hit)
    // while expert 2 has 2 hits and experts 0, 3 have 5 hits each.
    for ([_]usize{ 0, 1, 2, 3 }) |e| {
        res_map[e] = @intCast(e);
        tracker.setResident(0, e, true);
    }
    _ = tracker.recordAccessWithSpac(0, 1, &res_map, false, &spac);
    for (0..2) |_| _ = tracker.recordAccessWithSpac(0, 2, &res_map, false, &spac);
    for (0..5) |_| {
        _ = tracker.recordAccessWithSpac(0, 0, &res_map, false, &spac);
        _ = tracker.recordAccessWithSpac(0, 3, &res_map, false, &spac);
    }

    // Train token 77 -> layer 0 expert 1, then issue draft lookahead predicting token 77.
    spac.observeStep(77, 0, &.{1});
    var cands: [4]moe_spac.PrefetchCandidate = undefined;
    _ = spac.predictDraftExperts(&.{77}, &.{0.90}, &tracker.scores, &tracker.layer_weight, &res_map, invalid_slot, &cands);

    // Cold miss on expert 12 must shield resident expert 1 and evict expert 2 instead!
    const dec = tracker.recordAccessWithSpac(0, 12, &res_map, false, &spac).?;
    try std.testing.expect(dec.promote);
    try std.testing.expectEqual(@as(?u32, 2), dec.victim);
    try std.testing.expectEqual(@as(u64, 1), spac.stats.eviction_shields);
}
