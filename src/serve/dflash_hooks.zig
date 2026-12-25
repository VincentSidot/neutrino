//! Zero-PTX-diff DFlash-2 target-model tap hooks for Qwen4-35B-A3B (`#151`).
//!
//! Contract verified from `incoai/Qwen4-35B-A3B-DFlash2` and
//! `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` `config.json`:
//! - `target_layer_ids = [19, 23, 27, 31, 35]` (5 post-layer hidden-state taps)
//! - `block_size = 8`, `hidden_size = 2048` (`res_hc` holds `4 * 2048` mHC streams)
//!
//! Why zero PTX diff?
//! Instead of modifying any Qwen4 kernel or adding branches inside `src/blocks/qwen4/`,
//! `Qwen4TapPlan` splits `Model.launches(.phases)` at comptime right after visits
//! `1 + layer_id` (`[20, 24, 28, 32, 36]`). When DFlash-2 is attached, `Qwen4TapRunner`
//! captures ONE single CUDA Graph interleaving the 6 launch segments with 5 native
//! `cuMemcpyDtoDAsync` graph memcpy nodes copying `"res_hc"` into a reusable GPU
//! side-output buffer `taps_dev` (`[5, max_rows, hc_dim]` FP32). When DFlash-2 is
//! disabled, default builds run completely unchanged (0 bytes PTX diff, 0 bytes VRAM).

const std = @import("std");
const log = std.log.scoped(.qwen4_dflash);
const cuda = @import("cuda");
const dflash = @import("dflash");
const runtime = @import("runtime");
const engine = @import("engine");
const spec = @import("spec.zig");

const Allocator = std.mem.Allocator;

/// Target layer indices tapped for `Qwen4-35B-A3B-DFlash2`.
pub const qwen4_target_layer_ids = [_]u32{ 19, 23, 27, 31, 35 };
/// Number of hidden-state tap layers (`5`).
pub const qwen4_num_taps: usize = qwen4_target_layer_ids.len;
/// DFlash-2 draft block size for Qwen4-35B-A3B (`8`).
pub const qwen4_block_size: u32 = 8;
/// Qwen4 hidden dimension (`d_model = 2048`).
pub const qwen4_hidden_size: usize = 2048;
/// Qwen4 Hyper-Connections stream multiplicity (`hc_mult = 4`).
pub const qwen4_hc_mult: usize = 4;

/// Contiguous slice `[first .. first + count)` inside `Model.launches(level)`.
pub const LaunchRange = struct {
    first: usize,
    count: usize,
};

/// Comptime segmented launch-range plan splitting `Model.launches(level)` right
/// after each layer in `tap_layers` (visits `1 + layer_id`, since visit `0` is `Embed`).
/// Produces zero kernel or PTX changes in `Model`.
pub fn Qwen4TapPlan(comptime Model: type, comptime tap_layers: []const u32) type {
    comptime {
        std.debug.assert(tap_layers.len > 0);
        for (1..tap_layers.len) |i| {
            std.debug.assert(tap_layers[i - 1] < tap_layers[i]);
        }
    }

    const num_taps = tap_layers.len;
    const num_segments = num_taps + 1;
    const res_hc_info = Model.register("res_hc");

    return struct {
        /// Number of tapped layers (`5` for Qwen4 DFlash-2).
        pub const tap_count: usize = num_taps;
        /// Number of contiguous launch segments separated by the `tap_count` tap copies (`6`).
        pub const segment_count: usize = num_segments;
        /// Visit indices corresponding to pre-layer `tap_layers` (`visit = layer_id`, i.e.,
        /// immediately after `layer_id - 1`, matching SGLang `if i in layers_to_capture`
        /// captured right before layer `i` executes; visit `0` is `Embed`).
        pub const tap_visits: [num_taps]u32 = blk: {
            var out: [num_taps]u32 = undefined;
            for (tap_layers, 0..) |lid, i| {
                std.debug.assert(lid >= 1);
                out[i] = lid + 1;
            }
            break :blk out;
        };
        /// Byte size of one `"res_hc"` row (`4 * 2048 * 4 = 32,768 B`).
        pub const tap_row_bytes: usize = res_hc_info.row_bytes;

        /// Byte stride of one tap slot `[max_rows, res_hc]` inside `taps_dev`.
        pub fn tapSlotBytes(max_rows: usize) usize {
            return max_rows * tap_row_bytes;
        }

        /// Total byte size of the reusable GPU tap side-output `[tap_count, max_rows, res_hc]`.
        pub fn totalTapBytes(max_rows: usize) usize {
            return num_taps * tapSlotBytes(max_rows);
        }

        /// Byte offset of `(tap_idx, row)` inside `[tap_count, max_rows, res_hc]`.
        pub fn tapOffsetBytes(tap_idx: usize, row: usize, max_rows: usize) usize {
            std.debug.assert(tap_idx < num_taps);
            std.debug.assert(row < max_rows);
            return (tap_idx * max_rows + row) * tap_row_bytes;
        }

        /// Computes the `num_segments` exact contiguous launch ranges covering
        /// `Model.launches(level)` with boundaries placed immediately after each
        /// tapped layer's final kernel launch.
        pub fn segments(comptime level: runtime.Level) [num_segments]LaunchRange {
            return comptime blk: {
                @setEvalBranchQuota(1_000_000);
                const launches = Model.launches(level);
                var out: [num_segments]LaunchRange = undefined;
                var seg_start: usize = 0;

                for (tap_visits, 0..) |target_visit, ti| {
                    var last_idx: ?usize = null;
                    for (launches, 0..) |l, idx| {
                        if (l.visit == target_visit) last_idx = idx;
                    }
                    const end_exclusive = (last_idx orelse @compileError("DFlash tap visit not found in model plan")) + 1;
                    std.debug.assert(end_exclusive > seg_start);
                    out[ti] = .{
                        .first = seg_start,
                        .count = end_exclusive - seg_start,
                    };
                    seg_start = end_exclusive;
                }

                std.debug.assert(seg_start < launches.len);
                out[num_taps] = .{
                    .first = seg_start,
                    .count = launches.len - seg_start,
                };
                break :blk out;
            };
        }

        /// Computes `num_segments` launch ranges splitting immediately after the
        /// `hc_idx`-th (`0` = attn `hcMix` -> `"cur"` entry 0, `1` = ffn `hcMix` -> `"cur"` entry 1)
        /// `hc_gate_mix` launch of `visit = lid + visit_offset`.
        pub fn segmentsAtHcMix(comptime level: runtime.Level, comptime visit_offset: u32, comptime hc_idx: u32) [num_segments]LaunchRange {
            return comptime blk: {
                @setEvalBranchQuota(1_000_000);
                const launches = Model.launches(level);
                var out: [num_segments]LaunchRange = undefined;
                var seg_start: usize = 0;

                for (tap_layers, 0..) |lid, ti| {
                    const target_visit = lid + visit_offset;
                    var hit_idx: ?usize = null;
                    var seen: u32 = 0;
                    for (launches, 0..) |l, idx| {
                        const pname = Model.kernels[l.kernel].phase.name;
                        if (l.visit == target_visit and (std.mem.eql(u8, pname, "hc_gate_mix") or std.mem.eql(u8, pname, "hc_mixed"))) {
                            if (seen == hc_idx) {
                                hit_idx = idx;
                                break;
                            }
                            seen += 1;
                        }
                    }
                    const end_exclusive = (hit_idx orelse @compileError("DFlash hc_gate_mix visit not found")) + 1;
                    std.debug.assert(end_exclusive > seg_start);
                    out[ti] = .{ .first = seg_start, .count = end_exclusive - seg_start };
                    seg_start = end_exclusive;
                }

                std.debug.assert(seg_start < launches.len);
                out[num_taps] = .{ .first = seg_start, .count = launches.len - seg_start };
                break :blk out;
            };
        }

        /// Launch index in `Model.launches(.ops)` of `head_quant` immediately followed by `result_output`.
        pub fn headQuantOpsIndex() usize {
            return comptime blk: {
                @setEvalBranchQuota(1_000_000);
                const launches = Model.launches(.ops);
                for (launches, 0..) |l, idx| {
                    if (std.mem.eql(u8, Model.kernels[l.kernel].phase.name, "head_quant")) {
                        std.debug.assert(idx + 1 < launches.len);
                        std.debug.assert(std.mem.eql(u8, Model.kernels[launches[idx + 1].kernel].phase.name, "result_output"));
                        break :blk idx;
                    }
                }
                @compileError("head_quant phase not found in Model.launches(.ops)");
            };
        }
    };
}

/// Runtime zero-PTX-diff CUDA Graph tap runner for a Qwen4 `engine.Engine(Model)`.
/// Allocates `taps_dev` and captures tapped graphs ONLY when instantiated (0 overhead when disabled).
pub fn Qwen4TapRunner(comptime Model: type) type {
    const plan = Qwen4TapPlan(Model, &qwen4_target_layer_ids);
    const max_rows: usize = Model.sized_for.max_rows;

    return struct {
        const Self = @This();

        /// Reusable GPU tap buffer `[5, max_rows, hc_dim]` FP32.
        taps_dev: cuda.DevicePtr,
        /// Per-row-count cached CUDA graphs interleaving Qwen4 `.phases` segments + 5 DtoD tap copies.
        graphs: [max_rows]?cuda.GraphExec = @splat(null),

        /// Allocates the reusable GPU tap side-output buffer under `vram_limit`.
        pub fn init(vram_limit: u64) engine.Error!Self {
            const bytes = plan.totalTapBytes(max_rows);
            const info = try cuda.memInfo();
            if (info.used() + bytes > vram_limit) return error.VramBudgetExceeded;
            const taps_dev = try cuda.memory.alloc(bytes);
            errdefer cuda.memory.free(taps_dev) catch |err| log.warn("qwen4 dflash taps_dev free failed: {t}", .{err});
            try cuda.memory.memsetD8(taps_dev, 0, bytes);
            return .{ .taps_dev = taps_dev };
        }

        /// Destroys all captured tapped graphs and frees `taps_dev`.
        pub fn deinit(self: *Self) void {
            for (&self.graphs) |*slot| {
                if (slot.*) |exec| {
                    exec.destroy() catch |err| log.warn("qwen4 dflash graph destroy failed: {t}", .{err});
                    slot.* = null;
                }
            }
            if (self.taps_dev != 0) {
                cuda.memory.free(self.taps_dev) catch |err| log.warn("qwen4 dflash taps_dev free failed: {t}", .{err});
                self.taps_dev = 0;
            }
        }

        /// Returns the device pointer for `(tap_idx, row)` inside `taps_dev`.
        pub fn tapPtr(self: *const Self, tap_idx: usize, row: usize) cuda.DevicePtr {
            return self.taps_dev + plan.tapOffsetBytes(tap_idx, row, max_rows);
        }

        /// Queues one tapped `.phases` step on `eng.stream` using a single captured CUDA graph
        /// (lazy capture on first use per `eng.rows`), populating `self.taps_dev[0..5, 0..rows]`.
        pub fn enqueue(self: *Self, eng: *engine.Engine(Model)) engine.Error!void {
            std.debug.assert(eng.rows >= 1 and eng.rows <= max_rows);
            const exec = try self.graphFor(eng);
            try eng.enqueueGraph(exec);
        }

        /// Runs one tapped `.phases` step and waits for completion on `eng.stream`.
        pub fn run(self: *Self, eng: *engine.Engine(Model)) engine.Error!void {
            try self.enqueue(eng);
            try eng.wait();
        }

        fn graphFor(self: *Self, eng: *engine.Engine(Model)) engine.Error!cuda.GraphExec {
            const slot = &self.graphs[eng.rows - 1];
            if (slot.*) |exec| return exec;
            const exec = try self.captureTappedGraph(eng);
            slot.* = exec;
            return exec;
        }

        fn captureTappedGraph(self: *Self, eng: *engine.Engine(Model)) engine.Error!cuda.GraphExec {
            const segs = comptime plan.segments(.phases);
            const copy_bytes: usize = @as(usize, eng.rows) * plan.tap_row_bytes;
            const res_hc_ptr = eng.registerPtr("res_hc", 0);

            try eng.stream.beginCapture(.global);
            self.recordTappedSegments(eng, &segs, res_hc_ptr, copy_bytes) catch |err| {
                const partial = eng.stream.endCapture() catch return err;
                partial.destroy() catch |derr| log.warn("qwen4 dflash partial graph destroy failed: {t}", .{derr});
                return err;
            };
            const captured = try eng.stream.endCapture();
            defer captured.destroy() catch |err| log.warn("qwen4 dflash graph destroy failed: {t}", .{err});
            return try captured.instantiate(.{});
        }

        fn recordTappedSegments(
            self: *Self,
            eng: *engine.Engine(Model),
            segs: *const [plan.segment_count]LaunchRange,
            res_hc_ptr: cuda.DevicePtr,
            copy_bytes: usize,
        ) engine.Error!void {
            inline for (0..plan.tap_count) |ti| {
                try eng.enqueuePart(.phases, segs[ti].first, segs[ti].count);
                try cuda.memory.copyDtoDAsync(
                    self.taps_dev + ti * plan.tapSlotBytes(max_rows),
                    res_hc_ptr,
                    copy_bytes,
                    eng.stream,
                );
            }
            try eng.enqueuePart(.phases, segs[plan.tap_count].first, segs[plan.tap_count].count);
        }
    };
}

/// Complete zero-PTX-diff DFlash-2 bridge for Qwen4-35B-A3B (`#151`/`#154`).
///
/// Combines:
/// - `dflash.DFlash2Engine` (`incoai/Qwen4-35B-A3B-DFlash2` or `...-Agent`,
///   `block_size = 8`, `SWA = 2048`, `~280 MiB` VRAM in `Q8_0`),
/// - Segmented CUDA Graph tap capture (`[19, 23, 27, 31, 35]`) with in-graph
///   `dflashReduceHcMeanTap` collapsing Qwen4's 4 mHC streams (`0.25 * sum`),
/// - Zero-duplication reuse of `main_gpu`'s own `Embed` (launch 0) and
///   `head_quant + result_output` (`Q6_K` `output.weight`) + 0-spill GPU Top-16.
pub fn Qwen4DFlashBridge(comptime Model: type) type {
    const plan = Qwen4TapPlan(Model, &qwen4_target_layer_ids);
    const max_rows: usize = Model.sized_for.max_rows;
    const head_quant_idx: usize = plan.headQuantOpsIndex();

    return struct {
        const Self = @This();

        /// Errors returned by `Qwen4DFlashBridge`.
        pub const BridgeError = error{
            ConfigMismatch,
            OutOfMemory,
            VramLimitExceeded,
        } || dflash.engine.Error || engine.Error || cuda.Error;

        gpa: Allocator,
        drafter: dflash.DFlash2Engine,
        copy_strided_tap: cuda.Function,
        topk16_s1: cuda.Function,
        topk16_s2: cuda.Function,
        /// Reusable `[max_taps_rows, 5 * 2048]` FP32 reduced tap buffer (`40 KiB / tok`).
        taps_dev: cuda.DevicePtr,
        taps_cap_rows: u32,
        taps_bytes: u64,
        /// Compact GPU Top-16 scratch for up to `block_size` draft slots (`~130 KiB`).
        topk_pv: cuda.DevicePtr,
        topk_pi: cuda.DevicePtr,
        topk_out_i: cuda.DevicePtr,
        topk_out_v: cuda.DevicePtr,
        /// Per-row-count tapped CUDA graphs for `main_gpu` (`1..max_rows`).
        graphs: [max_rows]?cuda.GraphExec = @splat(null),
        mask_embed: [qwen4_hidden_size]f32 = @splat(0.0),
        anchor_embed: [qwen4_hidden_size]f32 = @splat(0.0),

        /// Initializes the Qwen4 DFlash-2 bridge under `vram_limit`, caching `mask_token_id` embedding.
        pub fn init(
            gpa: Allocator,
            io: std.Io,
            main_gpu: *engine.Engine(Model),
            dflash_path: []const u8,
            taps_cap_rows: u32,
            vram_limit: u64,
        ) BridgeError!Self {
            const eff_taps_rows: u32 = @max(taps_cap_rows, @as(u32, @intCast(max_rows)));
            var drafter = try dflash.DFlash2Engine.init(gpa, io, dflash_path, .{
                .weight_format = .q8_0,
                .max_full_ctx = 4096,
                .ctx_chunk_tokens = eff_taps_rows,
                .vram_ceiling_bytes = vram_limit,
            });
            errdefer drafter.deinit();

            const dc = drafter.config();
            if (dc.hidden_size != qwen4_hidden_size or
                dc.num_target_taps != qwen4_num_taps or
                dc.vocab_size != spec.qwen4.vocab_size)
            {
                return error.ConfigMismatch;
            }

            const copy_strided_tap = try drafter.kernelFn("dflashCopyStridedTap");
            const topk16_s1 = try drafter.kernelFn("dflashTopK16Stage1");
            const topk16_s2 = try drafter.kernelFn("dflashTopK16Stage2");

            const taps_bytes: u64 = @as(u64, eff_taps_rows) * qwen4_num_taps * qwen4_hidden_size * @sizeOf(f32);
            const slots_cap: usize = @max(dc.draftSlots(), 8);
            const pv_bytes: usize = slots_cap * 1024 * @sizeOf(f32);
            const out_bytes: usize = slots_cap * 16 * @sizeOf(f32);
            const extra_bytes: u64 = taps_bytes + 2 * pv_bytes + 2 * out_bytes;
            try cuda.transfer.checkVramCeiling(vram_limit, extra_bytes);

            const taps_dev = try cuda.memory.alloc(@intCast(taps_bytes));
            errdefer cuda.memory.free(taps_dev) catch |err| log.warn("qwen4 dflash taps_dev free failed: {t}", .{err});
            const topk_pv = try cuda.memory.alloc(pv_bytes);
            errdefer cuda.memory.free(topk_pv) catch |err| log.warn("qwen4 dflash topk_pv free failed: {t}", .{err});
            const topk_pi = try cuda.memory.alloc(pv_bytes);
            errdefer cuda.memory.free(topk_pi) catch |err| log.warn("qwen4 dflash topk_pi free failed: {t}", .{err});
            const topk_out_i = try cuda.memory.alloc(out_bytes);
            errdefer cuda.memory.free(topk_out_i) catch |err| log.warn("qwen4 dflash topk_out_i free failed: {t}", .{err});
            const topk_out_v = try cuda.memory.alloc(out_bytes);
            errdefer cuda.memory.free(topk_out_v) catch |err| log.warn("qwen4 dflash topk_out_v free failed: {t}", .{err});

            var self: Self = .{
                .gpa = gpa,
                .drafter = drafter,
                .copy_strided_tap = copy_strided_tap,
                .topk16_s1 = topk16_s1,
                .topk16_s2 = topk16_s2,
                .taps_dev = taps_dev,
                .taps_cap_rows = eff_taps_rows,
                .taps_bytes = taps_bytes,
                .topk_pv = topk_pv,
                .topk_pi = topk_pi,
                .topk_out_i = topk_out_i,
                .topk_out_v = topk_out_v,
            };
            try self.lookupEmbed(main_gpu, dc.mask_token_id, &self.mask_embed);
            log.info("Qwen4 DFlash-2 bridge ready: block={d} top_k={d} mask_id={d} drafter={d:.1} MiB", .{
                dc.block_size,
                dc.selector_top_k,
                dc.mask_token_id,
                @as(f64, @floatFromInt(drafter.total_vram_bytes + extra_bytes)) / (1024.0 * 1024.0),
            });
            return self;
        }

        /// Releases all GPU buffers, CUDA graphs, and drafter state.
        pub fn deinit(self: *Self) void {
            for (&self.graphs) |*slot| {
                if (slot.*) |exec| {
                    exec.destroy() catch |err| log.warn("qwen4 dflash graph destroy failed: {t}", .{err});
                    slot.* = null;
                }
            }
            inline for (.{ self.topk_out_v, self.topk_out_i, self.topk_pi, self.topk_pv, self.taps_dev }) |ptr| {
                if (ptr != 0) cuda.memory.free(ptr) catch |err| log.warn("qwen4 dflash buf free failed: {t}", .{err});
            }
            self.drafter.deinit();
            self.* = undefined;
        }

        /// Resets DFlash-2 KV cache cursor to `0`.
        pub fn reset(self: *Self) void {
            self.drafter.reset();
        }

        /// Rewinds DFlash-2 KV cursor to `new_ctx_len`.
        pub fn rollbackKv(self: *Self, new_ctx_len: u32) BridgeError!void {
            try self.drafter.rollbackKv(new_ctx_len);
        }

        /// Looks up one raw FP32 token embedding `[2048]` via `main_gpu`'s own `Embed` launch 0.
        pub fn lookupEmbed(
            self: *Self,
            main_gpu: *engine.Engine(Model),
            token_id: u32,
            dst: *[qwen4_hidden_size]f32,
        ) BridgeError!void {
            _ = self;
            try main_gpu.setStepFlagsAsync(0);
            try main_gpu.setStepAsync(0, 1);
            try main_gpu.writeRowsAsync("tokens", std.mem.asBytes(&token_id));
            try main_gpu.enqueuePart(.ops, 0, 1);
            try main_gpu.wait();
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(dst), main_gpu.registerPtr("embd", 0));
        }

        /// Enqueues one tapped `.phases` step on `main_gpu` using a captured CUDA graph
        /// (lazy capture per `main_gpu.rows`), writing mean-reduced taps `[rows, 5 * 2048]` into `self.taps_dev`.
        pub fn enqueueMainTapped(self: *Self, main_gpu: *engine.Engine(Model)) BridgeError!void {
            std.debug.assert(main_gpu.rows >= 1 and main_gpu.rows <= max_rows);
            const slot = &self.graphs[main_gpu.rows - 1];
            if (slot.* == null) {
                slot.* = try self.captureMainTappedGraph(main_gpu);
            }
            try main_gpu.enqueueGraph(slot.*.?);
        }

        /// Runs one tapped `.ops` chunk on any Qwen4 engine (e.g. `prefill_gpu`), copying
        /// post-layer `hc_mix` (`cur` entry 0) `[rows, 5 * 2048]` taps into `self.taps_dev`
        /// and ingesting them into DFlash-2 KV.
        pub fn runPrefillTapped(
            self: *Self,
            comptime PrefillModel: type,
            pf_gpu: *engine.Engine(PrefillModel),
            start_pos: u32,
        ) BridgeError!void {
            const pf_plan = Qwen4TapPlan(PrefillModel, &qwen4_target_layer_ids);
            const segs = comptime pf_plan.segmentsAtHcMix(.ops, 2, 0);
            const rows: u32 = pf_gpu.rows;
            std.debug.assert(rows <= self.taps_cap_rows);
            const cur_ptr = pf_gpu.registerPtr("cur", 0);
            const cur_stride_f32: u32 = @intCast(comptime PrefillModel.register("cur").row_bytes / @sizeOf(f32));

            inline for (0..pf_plan.tap_count) |ti| {
                try pf_gpu.enqueuePart(.ops, segs[ti].first, segs[ti].count);
                try cuda.launch(self.copy_strided_tap, .{
                    .grid = .{ .x = (qwen4_hidden_size + 255) / 256, .y = rows },
                    .block = .{ .x = 256 },
                    .stream = pf_gpu.stream,
                }, .{
                    cur_ptr,
                    self.taps_dev,
                    cur_stride_f32,
                    @as(u32, qwen4_hidden_size),
                    @as(u32, @intCast(ti)),
                    @as(u32, qwen4_num_taps),
                });
            }
            try pf_gpu.enqueuePart(.ops, segs[pf_plan.tap_count].first, segs[pf_plan.tap_count].count);
            try pf_gpu.wait();
            try self.ingestTaps(rows, start_pos);
        }

        /// Ingests `n_tokens` contiguous mean-reduced taps from `self.taps_dev` into DFlash-2 KV.
        pub fn ingestTaps(self: *Self, n_tokens: u32, start_pos: u32) BridgeError!void {
            if (n_tokens == 0) return;
            try self.drafter.updateContextKv(self.taps_dev, n_tokens, start_pos);
            try self.drafter.stream.synchronize();
        }

        /// Drafts up to `max_slots` (`<= 7`) tokens via DFlash-2 anchored at `anchor_token_id`.
        pub fn draftBlock(
            self: *Self,
            main_gpu: *engine.Engine(Model),
            anchor_token_id: u32,
            max_slots: u32,
            greedy: bool,
            temperature: f32,
            uniforms: []const f32,
        ) BridgeError!dflash.DraftOutput {
            try self.lookupEmbed(main_gpu, anchor_token_id, &self.anchor_embed);
            var cb_ctx: LmHeadCbCtx = .{
                .bridge = self,
                .main_gpu = main_gpu,
            };
            return self.drafter.draftBlock(.{
                .anchor_token_id = anchor_token_id,
                .anchor_embed = &self.anchor_embed,
                .mask_embed = &self.mask_embed,
                .lm_head = .{
                    .ctx = &cb_ctx,
                    .topKFn = LmHeadCbCtx.topKFn,
                },
                .new_ctx_taps = null,
                .max_slots = max_slots,
                .mode = .{
                    .linear = .{
                        .greedy = greedy,
                        .temperature = if (temperature > 0.0) temperature else 1.0,
                        .uniforms = uniforms,
                    },
                },
            });
        }

        const LmHeadCbCtx = struct {
            bridge: *Self,
            main_gpu: *engine.Engine(Model),

            fn topKFn(
                ctx: *anyopaque,
                hidden_dev: cuda.DevicePtr,
                _: []const f32,
                n_slots: u32,
                top_k: u32,
                out_ids: []u32,
                out_logits: []f32,
            ) anyerror!void {
                const self: *LmHeadCbCtx = @ptrCast(@alignCast(ctx));
                std.debug.assert(top_k == 16 and n_slots <= max_rows);
                const mg = self.main_gpu;
                const b = self.bridge;
                const v: u32 = spec.qwen4.vocab_size;

                // Copy `[n_slots, 2048]` FP32 into `main_gpu`'s `result_norm`, run `head_quant + result_output`!
                try mg.setStepFlagsAsync(0);
                try mg.setStepAsync(0, n_slots);
                try cuda.memory.copyDtoDAsync(
                    mg.registerPtr("result_norm", 0),
                    hidden_dev,
                    @as(usize, n_slots) * qwen4_hidden_size * @sizeOf(f32),
                    mg.stream,
                );
                try mg.enqueuePart(.ops, head_quant_idx, 2);

                try cuda.launch(b.topk16_s1, .{
                    .grid = .{ .x = 64, .y = n_slots },
                    .block = .{ .x = 256 },
                    .stream = mg.stream,
                }, .{ mg.registerPtr("logits", 0), b.topk_pv, b.topk_pi, v });
                try cuda.launch(b.topk16_s2, .{
                    .grid = .{ .x = n_slots },
                    .block = .{ .x = 256 },
                    .stream = mg.stream,
                }, .{ b.topk_pv, b.topk_pi, b.topk_out_i, b.topk_out_v });
                try mg.wait();

                const need: usize = @as(usize, n_slots) * 16;
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out_ids[0..need]), b.topk_out_i);
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out_logits[0..need]), b.topk_out_v);
            }
        };

        fn captureMainTappedGraph(self: *Self, main_gpu: *engine.Engine(Model)) BridgeError!cuda.GraphExec {
            const segs = comptime plan.segmentsAtHcMix(.phases, 2, 0);
            const cur_ptr = main_gpu.registerPtr("cur", 0);
            const cur_stride_f32: u32 = @intCast(comptime Model.register("cur").row_bytes / @sizeOf(f32));
            const rows: u32 = main_gpu.rows;

            try main_gpu.stream.beginCapture(.thread_local);
            self.recordMainTappedCur(main_gpu, &segs, cur_ptr, cur_stride_f32, rows) catch |err| {
                const partial = main_gpu.stream.endCapture() catch return err;
                partial.destroy() catch |derr| log.warn("qwen4 dflash partial graph destroy failed: {t}", .{derr});
                return err;
            };
            const captured = try main_gpu.stream.endCapture();
            defer captured.destroy() catch |err| log.warn("qwen4 dflash graph destroy failed: {t}", .{err});
            return try captured.instantiate(.{});
        }

        fn recordMainTappedCur(
            self: *Self,
            main_gpu: *engine.Engine(Model),
            segs: *const [plan.segment_count]LaunchRange,
            cur_ptr: cuda.DevicePtr,
            cur_stride_f32: u32,
            rows: u32,
        ) BridgeError!void {
            inline for (0..plan.tap_count) |ti| {
                try main_gpu.enqueuePart(.phases, segs[ti].first, segs[ti].count);
                try cuda.launch(self.copy_strided_tap, .{
                    .grid = .{ .x = (qwen4_hidden_size + 255) / 256, .y = rows },
                    .block = .{ .x = 256 },
                    .stream = main_gpu.stream,
                }, .{
                    cur_ptr,
                    self.taps_dev,
                    cur_stride_f32,
                    @as(u32, qwen4_hidden_size),
                    @as(u32, @intCast(ti)),
                    @as(u32, qwen4_num_taps),
                });
            }
            try main_gpu.enqueuePart(.phases, segs[plan.tap_count].first, segs[plan.tap_count].count);
        }
    };
}

// ============================================================================
// Unit Tests
// ============================================================================

test "Qwen4TapPlan splits qwen4_35b_a3b cleanly at [19, 23, 27, 31, 35] with zero kernel changes" {
    const qwen4_layout = spec.qwen4.main_model.layout;
    const plan = Qwen4TapPlan(qwen4_layout, &qwen4_target_layer_ids);

    try std.testing.expectEqual(@as(usize, 5), plan.tap_count);
    try std.testing.expectEqual(@as(usize, 6), plan.segment_count);
    try std.testing.expectEqual(@as(usize, qwen4_hc_mult * qwen4_hidden_size * @sizeOf(f32)), plan.tap_row_bytes);

    inline for ([_]runtime.Level{ .phases, .ops }) |level| {
        const launches = comptime qwen4_layout.launches(level);
        const segs = comptime plan.segments(level);

        var total: usize = 0;
        for (segs, 0..) |seg, si| {
            try std.testing.expect(seg.count > 0);
            try std.testing.expectEqual(total, seg.first);
            total += seg.count;

            if (si < plan.tap_count) {
                const expected_visit: u32 = qwen4_target_layer_ids[si] + 1;
                const last_in_seg = launches[seg.first + seg.count - 1];
                const first_in_next = launches[seg.first + seg.count];
                try std.testing.expectEqual(expected_visit, last_in_seg.visit);
                try std.testing.expectEqual(expected_visit + 1, first_in_next.visit);
            }
        }
        try std.testing.expectEqual(launches.len, total);

        // Verify post-layer `hc_mix` (`cur` entry 0) split at layer `lid + 1` (`visit = lid + 2`).
        const hc_segs = comptime plan.segmentsAtHcMix(level, 2, 0);
        var hc_total: usize = 0;
        for (hc_segs, 0..) |seg, si| {
            try std.testing.expect(seg.count > 0);
            try std.testing.expectEqual(hc_total, seg.first);
            hc_total += seg.count;
            if (si < plan.tap_count) {
                const last_in_seg = launches[seg.first + seg.count - 1];
                try std.testing.expectEqual(qwen4_target_layer_ids[si] + 2, last_in_seg.visit);
            }
        }
        try std.testing.expectEqual(launches.len, hc_total);
    }

    // Verify tap buffer offsets across W=8 rows stay strictly monotonic and in-bounds
    const w8: usize = qwen4_block_size;
    const total_b = plan.totalTapBytes(w8);
    try std.testing.expectEqual(@as(usize, 5 * 8 * 4 * 2048 * 4), total_b);
    var prev: usize = 0;
    for (0..plan.tap_count) |ti| {
        for (0..w8) |row| {
            const off = plan.tapOffsetBytes(ti, row, w8);
            if (ti > 0 or row > 0) try std.testing.expectEqual(prev + plan.tap_row_bytes, off);
            try std.testing.expect(off + plan.tap_row_bytes <= total_b);
            prev = off;
        }
    }
}
