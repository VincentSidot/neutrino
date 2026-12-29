//! Model loading, CUDA engine & graph initialization, and resource teardown
//! extracted from `scheduler.zig` (`#89`).

const std = @import("std");
const log = std.log.scoped(.scheduler);
const cuda = @import("cuda");
const quant = @import("quant");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const common = @import("common.zig");
const dflash_hooks = @import("dflash_hooks.zig");
const spec_mod = @import("spec.zig");
const slot_ops = @import("slot_ops.zig");
const types = @import("scheduler_types.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;
const Config = types.Config;
const release = common.releaseCuda;

/// Loads model weights, optional PLE Shard 2, tokenizer, paged decode/prefill engines,
/// optional solo draft engine, `PagePool`, `RadixPageCache`, L3 disk cache, Elastic MoE,
/// and ephemeral vision encoder into a `Scheduler` instance `Self`.
pub fn init(
    comptime Self: type,
    gpa: Allocator,
    io: std.Io,
    config: Config,
    main_images: []const [:0]const u8,
    mtp_images: ?[]const [:0]const u8,
    prefill_images: ?[]const [:0]const u8,
) Error!Self {
    const spec = Self.spec;
    const lay = slot_ops.Layout(spec);
    const main_model = Self.main_model;
    const mtp_model = Self.mtp_model;
    const main_layout = Self.main_layout;
    const prefill_layout = Self.prefill_layout;
    const mtp_layout = Self.mtp_layout;
    const ElasticPool = Self.ElasticPool;
    const max_rows = Self.max_rows;
    const prefill_rows = Self.max_prefill_rows;
    const hc_row_bytes = Self.hc_row_bytes;
    const ple_dim = Self.ple_dim;
    const vocab_size = Self.vocab_size;

    if (comptime !Self.multi_client) return error.PagedModeRequired;

    const t_all0 = std.Io.Clock.awake.now(io);
    var diag: weights.gguf.Diagnostic = .{};
    var header = try weights.gguf.parseFile(gpa, io, .cwd(), config.model_path, &diag);
    defer header.deinit();
    try weights.verifyCompatible(&header, main_model.profile.arch, main_layout.placements, &diag);
    try weights.verifyCompatible(&header, main_model.profile.arch, main_layout.elastic_placements, &diag);

    const resolved_name = common.resolveModelId(config.model_name, &header, Self.model_id);
    const model_name = try gpa.dupe(u8, resolved_name);
    errdefer gpa.free(model_name);

    var tok = try tokenizer.Tokenizer.fromGguf(gpa, &header);
    errdefer tok.deinit();

    var ple = if (comptime spec.has_ple)
        try common.PleSource.openWithPath(gpa, io, &header, config.model_path, config.ple_path, config.ple_mode)
    else
        @as(void, {});
    errdefer if (comptime spec.has_ple) ple.deinit(gpa, io);
    const t_hdr_ms = @as(f64, @floatFromInt(t_all0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;

    const t_main0 = std.Io.Clock.awake.now(io);
    const owns_ctx = config.external_context == null;
    var context: cuda.Context = if (config.external_context) |ext| blk: {
        try ext.setCurrent();
        break :blk ext;
    } else blk: {
        try cuda.init();
        const dev = try cuda.Device.get(0);
        break :blk try cuda.Context.create(dev, .{});
    };
    errdefer if (owns_ctx) release(context.destroy());
    const device = try cuda.Device.get(0);
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));

    var main_gpu = blk: {
        const main_arena = try common.loadWeightsArenaWithLora(gpa, io, config.model_path, &header, main_model, mtp_model, main_layout, .{
            .path = config.lora_path,
            .scale = config.lora_scale,
            .mode = config.lora_mode,
            .load_progress = config.load_progress,
        });
        defer gpa.free(main_arena);
        break :blk try engine.Engine(main_layout).init(main_images, main_arena, .{
            .vram_limit = config.vram_limit,
            .mega = null,
            .sequence = .{ .workers = sms, .lanes = 32 },
        });
    };
    errdefer main_gpu.deinit();
    const t_main_ms = @as(f64, @floatFromInt(t_main0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;

    const t_pf0 = std.Io.Clock.awake.now(io);
    var prefill_gpu: ?engine.Engine(prefill_layout) = null;
    errdefer if (prefill_gpu) |*p| p.deinit();
    if (prefill_images) |imgs| {
        if (prefill_rows > 1) {
            prefill_gpu = try engine.Engine(prefill_layout).initSharedAllPaged(
                main_layout,
                imgs,
                main_gpu.weights,
                main_gpu.state,
                main_gpu.host_state_dev,
                main_gpu.page_table,
                .{
                    .vram_limit = config.vram_limit,
                    .mega = null,
                    .sequence = .{ .workers = sms, .lanes = 32 },
                },
            );
        }
    }
    const t_pf_ms = @as(f64, @floatFromInt(t_pf0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;

    const t_mtp0 = std.Io.Clock.awake.now(io);

    var use_mtp = config.enable_mtp and config.dflash_path == null and mtp_images != null and max_rows > 1;
    if (use_mtp) {
        common.verifyDraftCompatible(&header, main_model, mtp_model, &diag) catch |err| {
            log.warn("GGUF lacks compatible blk.40 MTP tensors ({t}); disabling MTP", .{err});
            use_mtp = false;
        };
    }
    var mtp_gpu: ?engine.Engine(mtp_layout) = null;
    errdefer if (mtp_gpu) |*m| m.deinit();

    var prev_h_dev: cuda.DevicePtr = 0;
    errdefer if (prev_h_dev != 0) release(cuda.memory.free(prev_h_dev));

    var catchup_graphs: [max_rows]?cuda.GraphExec = @splat(null);
    errdefer for (&catchup_graphs) |*slot| {
        if (slot.*) |exec| release(exec.destroy());
        slot.* = null;
    };

    if (use_mtp) {
        mtp_gpu = blk: {
            const mtp_arena = try common.loadWeightsArena(gpa, io, config.model_path, &header, main_model, mtp_model, mtp_layout);
            defer gpa.free(mtp_arena);
            break :blk try engine.Engine(mtp_layout).initShared(main_layout, mtp_images.?, mtp_arena, main_gpu.weights, .{
                .vram_limit = config.vram_limit,
                .mega = null,
                .sequence = .{ .workers = sms, .lanes = 32 },
            });
        };
        prev_h_dev = try cuda.memory.alloc(hc_row_bytes);
        // Defer r=2..max_rows and catchup_graphs to lazy first-use capture (#155);
        // keep only r=1 warm so the first draft token has zero capture jitter.
        try mtp_gpu.?.setRows(1);
        try mtp_gpu.?.reset();
        try mtp_gpu.?.run(.phases_graph);
    }
    var dflash_bridge: if (spec == spec_mod.qwen4) ?dflash_hooks.Qwen4DFlashBridge(main_layout) else void =
        if (comptime spec == spec_mod.qwen4) null else @as(void, {});
    errdefer if (comptime spec == spec_mod.qwen4) {
        if (dflash_bridge) |*df| df.deinit();
    };
    if (comptime spec == spec_mod.qwen4) {
        if (config.dflash_path) |dp| {
            dflash_bridge = dflash_hooks.Qwen4DFlashBridge(main_layout).init(
                gpa,
                io,
                &main_gpu,
                dp,
                max_rows,
                config.vram_limit,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.CallbackFailed,
            };
        }
    }
    const t_mtp_ms = @as(f64, @floatFromInt(t_mtp0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;

    var pool = try page_cache.PagePool.init(gpa, main_layout.max_pages);
    errdefer pool.deinit(gpa);

    var radix = try page_cache.RadixPageCache.init(gpa, config.radix_checkpoint_bytes);
    errdefer radix.deinit(&pool);

    const max_disk_segs = @max(@as(usize, 1), main_layout.max_pages / disk_cache.segment_pages);
    const disk_seg_hashes_scratch = try gpa.alloc(u64, max_disk_segs);
    errdefer gpa.free(disk_seg_hashes_scratch);

    const disk_schema_fp = disk_cache.computeSchemaFingerprint(
        header.sha256_hex,
        @backingInt(main_model.limits.kv_format),
        quant.act.bits,
        lay.kv_page_total_bytes,
        lay.idx_page_total_bytes,
        lay.disk_snap_bytes,
    );
    var disk_store: ?*disk_cache.DiskCache = null;
    errdefer if (disk_store) |dc| dc.deinit();
    if (config.kv_disk_dir) |dir_path| {
        if (config.kv_disk_max_bytes > 0 and lay.disk_seg_bytes > 0) {
            disk_store = try disk_cache.DiskCache.openWithKeyRing(
                gpa,
                io,
                dir_path,
                disk_schema_fp,
                config.kv_disk_max_bytes,
                config.kv_key_ring,
            );
        }
    }

    const batch_cap = @max(max_rows, prefill_rows);
    const ple_batch = if (comptime spec.has_ple) try gpa.alloc(f32, batch_cap * ple_dim) else @as(void, {});
    errdefer if (comptime spec.has_ple) gpa.free(ple_batch);
    const ple_batch_next = if (comptime spec.has_ple) try gpa.alloc(f32, batch_cap * ple_dim) else @as(void, {});
    errdefer if (comptime spec.has_ple) gpa.free(ple_batch_next);
    const tok_batch = try gpa.alloc(u32, batch_cap);
    errdefer gpa.free(tok_batch);
    const logits_batch = try gpa.alloc(f32, max_rows * vocab_size);
    errdefer gpa.free(logits_batch);
    const match_pages_scratch = try gpa.alloc(u32, main_layout.max_pages);
    errdefer gpa.free(match_pages_scratch);
    var ngram_index = try common.NgramIndex.init(gpa);
    errdefer ngram_index.deinit(gpa);

    const t_el0 = std.Io.Clock.awake.now(io);
    var elastic_pool: if (spec.is_moe) ?ElasticPool else void = if (comptime spec.is_moe) null else @as(void, {});
    errdefer if (comptime spec.is_moe) {
        if (elastic_pool) |*ep| ep.deinit();
    };
    var moe_log_buf: []u32 = &.{};
    errdefer if (moe_log_buf.len > 0) gpa.free(moe_log_buf);
    if (comptime spec.is_moe and ElasticPool.enabled) {
        const max_moe_mib: u64 = ElasticPool.host_mirror_bytes >> 20;
        const requested_mib: u64 = if (config.initial_moe_vram_mib > 0) @min(config.initial_moe_vram_mib, max_moe_mib) else max_moe_mib;
        // Never exceed `vram_limit` (live runtime ceiling in daemon mode, `#191`) at startup even when
        // desktop apps / Blender hold VRAM or a preset sets an explicit `initial_moe_vram_mib`.
        const init_mib: u64 = blk: {
            const mi = cuda.memInfo() catch break :blk requested_mib;
            const limit_mib: u64 = config.vram_limit >> 20;
            const reserve_mib: u64 = 512;
            const used_mib: u64 = mi.used() >> 20;
            const avail_mib: u64 = if (limit_mib > used_mib + reserve_mib)
                limit_mib - used_mib - reserve_mib
            else
                0;
            break :blk @min(requested_mib, avail_mib);
        };
        elastic_pool = try ElasticPool.init(
            gpa,
            io,
            config.model_path,
            &header,
            main_gpu.weights,
            init_mib,
            config.elastic_policy,
        );
        moe_log_buf = try gpa.alloc(u32, ElasticPool.n_layers * max_rows * ElasticPool.top_k);
        @memset(moe_log_buf, 0);
    }
    const t_el_ms = @as(f64, @floatFromInt(t_el0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;

    const t_gr0 = std.Io.Clock.awake.now(io);
    // Pre-capture only r=1 decode graph at startup; r=2..max_rows and prefill
    // `ops_graph` rungs capture lazily on first use (`Engine.graphFor`, `#155`).
    // Zeroed page table maps logical page 0 -> physical page 0 cleanly.
    try main_gpu.reset();
    const zero_rows: [max_rows]u32 = @splat(0);
    try main_gpu.setStepFlagsAsync(runtime.abi.Step.flag_multi_client);
    try main_gpu.writeRowPositionsAsync(&zero_rows);
    try main_gpu.writeRowsAsync("row_slot", std.mem.sliceAsBytes(&zero_rows));
    try main_gpu.writeRowsAsync("row_prev_slot", std.mem.sliceAsBytes(&zero_rows));
    try main_gpu.setRows(1);
    try main_gpu.run(.phases_graph);
    try main_gpu.reset();
    if (comptime spec.is_moe) {
        if (config.hybrid_cpu_moe) {
            if (elastic_pool) |*ep| {
                try ep.setHybridCpuMoe(true, config.hybrid_cpu_threads, main_gpu.registerPtr("moe_probs", 0), null);
            }
        }
    }
    const t_gr_ms = @as(f64, @floatFromInt(t_gr0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;

    const t_vis0 = std.Io.Clock.awake.now(io);
    const mem_info = try cuda.memInfo();
    // Cap auto default prefill chunk at 512 (a pre-captured rung in `common.computeGraphSizes`)
    // so Qwen4 prefill cancellation stays < 200 ms (#204), while honoring explicit config values.
    const default_chunk: u32 = @min(@as(u32, prefill_rows), @as(u32, 512));
    const clamped_chunk: u32 = if (config.prefill_chunk == 0)
        default_chunk
    else
        @max(1, @min(config.prefill_chunk, prefill_rows));

    var arbiter = vram_arbiter.VramArbiter.init(io, config.vram_limit >> 20);
    const target_arb: *vram_arbiter.VramArbiter = config.external_arbiter orelse &arbiter;
    var vision_enc: ?vision.VisionEncoder = null;
    if (config.mmproj_path) |mp| {
        if (config.vision_kernel_image) |vk| {
            var enc = try vision.VisionEncoder.open(gpa, io, mp, vk);
            enc.vram_ceiling_bytes = config.vram_limit;
            target_arb.register(.vision, .{
                .initial_state = .pinned_host,
                .pinned_bytes = enc.weights_bytes,
                .idle_ttl_ms = 0,
            });
            vision_enc = enc;
        }
    }
    errdefer if (vision_enc) |*ve| {
        if (config.external_arbiter) |arb| arb.unregister(.vision);
        ve.deinit(gpa);
    };
    const t_vis_ms = @as(f64, @floatFromInt(t_vis0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;
    const t_all_ms = @as(f64, @floatFromInt(t_all0.untilNow(io, .awake).toNanoseconds())) / 1.0e6;
    log.info("scheduler init: hdr={d:.1}ms main={d:.1}ms prefill={d:.1}ms mtp={d:.1}ms elastic={d:.1}ms graphs={d:.1}ms vision={d:.1}ms total={d:.1}ms", .{
        t_hdr_ms,
        t_main_ms,
        t_pf_ms,
        t_mtp_ms,
        t_el_ms,
        t_gr_ms,
        t_vis_ms,
        t_all_ms,
    });

    const model_path_owned = try gpa.dupe(u8, config.model_path);
    errdefer gpa.free(model_path_owned);

    return .{
        .gpa = gpa,
        .io = io,
        .model_name = model_name,
        .model_path = model_path_owned,
        .context = context,
        .owns_context = owns_ctx,
        .tok = tok,
        .ple = ple,
        .main_gpu = main_gpu,
        .prefill_gpu = prefill_gpu,
        .mtp_gpu = mtp_gpu,
        .dflash_bridge = dflash_bridge,
        .prev_h_dev = prev_h_dev,
        .catchup_graphs = catchup_graphs,
        .pool = pool,
        .radix = radix,
        .disk_cache_store = disk_store,
        .disk_schema_fp = disk_schema_fp,
        .disk_seg_hashes_scratch = disk_seg_hashes_scratch,
        .prefill_chunk = clamped_chunk,
        .vram_used_mib = mem_info.used() / (1 << 20),
        .vram_total_mib = mem_info.total / (1 << 20),
        .ple_batch = ple_batch,
        .ple_batch_next = ple_batch_next,
        .tok_batch = tok_batch,
        .logits_batch = logits_batch,
        .match_pages_scratch = match_pages_scratch,
        .ngram_index = ngram_index,
        .elastic_pool = elastic_pool,
        .moe_log_buf = moe_log_buf,
        .arbiter = arbiter,
        .ext_arbiter = config.external_arbiter,
        .vision_enc = vision_enc,
    };
}

/// Releases all requests, sessions, radix checkpoints, page pool, CUDA engines, and context.
pub fn deinit(self: anytype) void {
    const Self = @TypeOf(self.*);
    const spec = Self.spec;
    for (self.requests.items) |*req| req.deinit(self.gpa, &self.pool);
    self.requests.deinit(self.gpa);
    for (self.sessions.items) |*sess| sess.deinit(self.gpa, &self.pool);
    self.sessions.deinit(self.gpa);
    self.radix.deinit(&self.pool);
    if (self.disk_cache_store) |dc| dc.deinit();
    self.gpa.free(self.disk_seg_hashes_scratch);
    self.pool.deinit(self.gpa);
    self.delta_buf.deinit(self.gpa);
    for (self.vision_cache.items) |*c| self.gpa.free(c.embd);
    self.vision_cache.deinit(self.gpa);
    if (self.vision_enc) |*ve| ve.deinit(self.gpa);
    if (self.moe_log_buf.len > 0) self.gpa.free(self.moe_log_buf);
    if (comptime spec.is_moe) {
        if (self.elastic_pool) |*ep| ep.deinit();
    }
    self.ngram_index.deinit(self.gpa);
    self.gpa.free(self.match_pages_scratch);
    self.gpa.free(self.logits_batch);
    self.gpa.free(self.tok_batch);
    if (comptime spec.has_ple) {
        self.gpa.free(self.ple_batch_next);
        self.gpa.free(self.ple_batch);
    }
    for (&self.catchup_graphs) |*slot| {
        if (slot.*) |exec| release(exec.destroy());
        slot.* = null;
    }
    if (self.prev_h_dev != 0) release(cuda.memory.free(self.prev_h_dev));
    if (comptime spec == spec_mod.qwen4) {
        if (self.dflash_bridge) |*df| df.deinit();
    }
    if (self.mtp_gpu) |*m| m.deinit();
    if (self.prefill_gpu) |*p| p.deinit();
    self.main_gpu.deinit();
    if (comptime spec.has_ple) self.ple.deinit(self.gpa, self.io);
    self.tok.deinit();
    if (self.ext_arbiter) |arb| {
        arb.setElasticHook(null);
        arb.unregister(.vision);
    }
    if (self.later_reader) |*lr| lr.deinit(self.gpa, self.io);
    self.gpa.free(self.model_path);
    self.gpa.free(self.model_name);
    if (self.owns_context) {
        release(self.context.destroy());
    }
    self.* = undefined;
}
