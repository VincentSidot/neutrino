//! Host side of a decode: device buffers of one model instance, and one token
//! step at each fusion level.
//!
//! Generic over the model: everything model-specific arrives through a
//! `runtime.Layout`. The CPU twin (`runtime.cpu`) mirrors this file on host memory.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const abi = runtime.abi;

/// Generic, comptime-parameterized Hybrid GPU/CPU MoE Expert Cache (`#125`).
pub const hybrid_moe_cache = @import("hybrid_moe_cache.zig");

/// How one token step is executed. All modes must leave the same bits.
pub const Mode = enum {
    /// One kernel launch per op.
    ops,
    /// The same launches, captured once in a CUDA graph and replayed.
    ops_graph,
    /// One launch per fused phase.
    phases,
    /// The fused phases in a CUDA graph.
    phases_graph,
    /// One launch for the whole step: phases separated by grid barriers.
    mega,

    /// The block implementation the mode runs.
    pub fn level(self: Mode) runtime.Level {
        return switch (self) {
            .ops, .ops_graph => .ops,
            .phases, .phases_graph, .mega => .phases,
        };
    }
};

/// Errors of this module.
pub const Error = cuda.Error || error{
    /// Allocating the model would take the card past the VRAM limit.
    VramBudgetExceeded,
    /// The driver rejected the embedded PTX; the log was printed.
    JitFailed,
    /// A megakernel's grid barrier gave up: the grid was stuck or was told to stop.
    KernelGaveUp,
    /// Queuing the step would write past the model's context-sized state (`max_ctx`).
    ContextExceeded,
    /// Computing a kernel's launch grid overflowed 32-bit coordinates.
    LaunchOverflow,
};

/// Most kernel images a model can be cut in.
pub const max_images = 16;

/// Launch geometry of the megakernel.
pub const MegaGrid = struct {
    /// CTAs. All must be resident at once for the grid barrier to complete:
    /// one per SM always is.
    workers: u32,
    /// Threads per CTA.
    lanes: u32 = 128,
};

/// Launch geometry of the sequence kernels (`desc.Phase.stages`): a fixed
/// grid, all of it resident at once for the grid barriers between stages.
pub const SequenceGrid = struct {
    /// CTAs: at most one per SM is always resident.
    workers: u32,
    /// Threads per CTA.
    lanes: u32 = 32,
};

/// Options of `Engine.init`.
pub const Options = struct {
    /// Limit for the whole card, other processes included (AGENTS.md).
    vram_limit: u64,
    /// Null for a model whose megakernel is not built.
    mega: ?MegaGrid,
    /// Null for a model without sequence kernels.
    sequence: ?SequenceGrid = null,
};

/// A model instance on the device. `Model` is a `runtime.Layout`. The CUDA context
/// that is current at `init` must be current for every other call.
pub fn Engine(comptime Model: type) type {
    return struct {
        /// One per kernel image; kernel `index` is in module `index % count`.
        modules: [max_images]cuda.Module,
        module_count: usize,
        stream: cuda.Stream,
        functions: [Model.kernels.len]cuda.Function,
        mega_function: ?cuda.Function,
        mega: MegaGrid,
        sequence: SequenceGrid,

        weights: cuda.DevicePtr,
        state: cuda.DevicePtr,
        registers: cuda.DevicePtr,
        visits: cuda.DevicePtr,
        /// `abi.Step` followed by `abi.Ctx`, in one small buffer.
        control: cuda.DevicePtr,
        /// Optional zero-copy pinned host-RAM backing store for `.kv_full` when `kv_host` is true.
        host_state: ?cuda.memory.MappedHostBuffer = null,
        /// Device-mapped address of `host_state` (`0` when unused).
        host_state_dev: cuda.DevicePtr = 0,
        /// Optional device page table `u32[max_slots][max_pages]` (`0` when `max_slots == 1`).
        page_table: cuda.DevicePtr = 0,
        /// Optional device MoE routing log `u32[n_layer][max_rows][top_k]` (`0` when `elastic_vram == false`).
        moe_log: cuda.DevicePtr = 0,
        owns_weights: bool = true,
        owns_state: bool = true,
        owns_host_state: bool = true,
        owns_page_table: bool = true,

        graphs: [2][Model.sized_for.max_rows]?cuda.GraphExec = @splat(@splat(null)),
        /// `Step.barrier` as the device will hold it when the queued work is done.
        barrier_base: u32 = 0,
        /// Next step position as tracked by the host (guards `max_ctx`).
        pos: u32 = 0,
        /// Rows of the current step; the host sizes grids with it.
        rows: u32 = 1,
        /// Active `abi.Step.flags` mirrored on the host (e.g. `flag_multi_client`).
        flags: u32 = 0,
        /// Active `abi.Step.rope_delta` mirrored on the host (`#67`).
        rope_delta: u32 = 0,
        /// JIT time of the module, as reported by the driver, in ms.
        jit_ms: f32 = 0,

        const Self = @This();
        const ctx_offset = std.mem.alignForward(u64, @sizeOf(abi.Step), 64);
        /// With the clock table (`abi.clock`), the buffer holds it too.
        const clock_bytes = if (abi.clock.enabled) Model.kernels.len * abi.clock.slots * @sizeOf(u64) else 0;
        const control_bytes = if (abi.clock.enabled) std.mem.alignForward(u64, abi.clock.offset + clock_bytes, runtime.layout.buffer_align) else runtime.layout.buffer_align;
        const visits_bytes = @sizeOf(Model.Visit) * Model.visit_count;

        /// Loads the kernels, allocates every buffer of the model for its
        /// worst case and uploads `weights` (the data section of the weights
        /// file). Nothing is allocated afterwards. `images` are the kernel
        /// modules the build made of the model, in order: PTX text, or
        /// cubins assembled by `ptxas`.
        pub fn init(images: []const [:0]const u8, weights: []const u8, options: Options) Error!Self {
            return initImpl(null, false, images, weights, 0, 0, 0, 0, options);
        }

        /// Like `init`, resolving tensors marked `shared` against another
        /// loaded model's `weights` device buffer (`shared_weights`) with zero
        /// duplication.
        pub fn initShared(comptime SharedModel: type, images: []const [:0]const u8, weights: []const u8, shared_weights: cuda.DevicePtr, options: Options) Error!Self {
            return initImpl(SharedModel, false, images, weights, shared_weights, 0, 0, 0, options);
        }

        /// Companion engine sharing both `weights` and `state` (KV + recurrent
        /// caches) from an already-loaded `SharedModel` with zero weight or
        /// state allocation (only scratch registers, visits, and control).
        pub fn initSharedAll(comptime SharedModel: type, images: []const [:0]const u8, shared_weights: cuda.DevicePtr, shared_state: cuda.DevicePtr, options: Options) Error!Self {
            return initImpl(SharedModel, true, images, &.{}, shared_weights, shared_state, 0, 0, options);
        }

        /// Like `initSharedAll`, also sharing a zero-copy pinned host-RAM KV arena
        /// (`shared_host_state`) from `SharedModel` when `kv_host` is enabled.
        pub fn initSharedAllWithHost(comptime SharedModel: type, images: []const [:0]const u8, shared_weights: cuda.DevicePtr, shared_state: cuda.DevicePtr, shared_host_state: cuda.DevicePtr, options: Options) Error!Self {
            return initImpl(SharedModel, true, images, &.{}, shared_weights, shared_state, shared_host_state, 0, options);
        }

        /// Like `initSharedAllWithHost`, also sharing the device page table
        /// (`shared_page_table`) from `SharedModel` when `max_slots > 1`.
        pub fn initSharedAllPaged(comptime SharedModel: type, images: []const [:0]const u8, shared_weights: cuda.DevicePtr, shared_state: cuda.DevicePtr, shared_host_state: cuda.DevicePtr, shared_page_table: cuda.DevicePtr, options: Options) Error!Self {
            return initImpl(SharedModel, true, images, &.{}, shared_weights, shared_state, shared_host_state, shared_page_table, options);
        }

        /// Like `initSharedAllPaged`, for a companion prefill engine of a shared
        /// draft/MTP model: own tensors & state come from `OwnModel`, while
        /// shared tensors (e.g. `token_embd.weight`) come from `SharedModel`.
        pub fn initSharedDual(
            comptime OwnModel: type,
            comptime SharedModel: type,
            images: []const [:0]const u8,
            own_weights: cuda.DevicePtr,
            shared_weights: cuda.DevicePtr,
            own_state: cuda.DevicePtr,
            own_host_state: cuda.DevicePtr,
            options: Options,
        ) Error!Self {
            return initImplDual(OwnModel, SharedModel, images, own_weights, shared_weights, own_state, own_host_state, options);
        }

        fn initImplDual(
            comptime OwnModel: type,
            comptime SharedModel: type,
            images: []const [:0]const u8,
            own_weights: cuda.DevicePtr,
            shared_weights: cuda.DevicePtr,
            own_state: cuda.DevicePtr,
            own_host_state: cuda.DevicePtr,
            options: Options,
        ) Error!Self {
            std.debug.assert(images.len >= 1 and images.len <= max_images);
            const info = try cuda.memInfo();
            const needed_bytes: u64 = Model.registers_bytes + std.mem.alignForward(u64, visits_bytes, runtime.layout.buffer_align) + control_bytes;
            if (info.used() + needed_bytes > options.vram_limit) return error.VramBudgetExceeded;

            var modules: [max_images]cuda.Module = undefined;
            var loaded: usize = 0;
            errdefer for (modules[0..loaded]) |module| release(module.unload());
            for (images) |image| {
                var error_log: [4096]u8 = undefined;
                var jit: cuda.Jit = .{ .error_log = &error_log };
                modules[loaded] = cuda.Module.loadPtx(image, &jit) catch |err| {
                    std.log.err("kernel image {d} rejected by the driver ({t}):\n{s}", .{ loaded, err, jit.errorText() });
                    return error.JitFailed;
                };
                loaded += 1;
            }

            var self: Self = .{
                .modules = modules,
                .module_count = loaded,
                .stream = undefined,
                .functions = undefined,
                .mega_function = if (options.mega != null) try modules[0].function(Model.mega_name) else null,
                .mega = options.mega orelse .{ .workers = 1 },
                .sequence = options.sequence orelse .{ .workers = 1 },
                .weights = own_weights,
                .state = own_state,
                .registers = 0,
                .visits = 0,
                .control = 0,
                .owns_weights = false,
                .owns_state = false,
                .owns_host_state = false,
                .owns_page_table = false,
                .host_state = null,
                .host_state_dev = own_host_state,
                .page_table = 0,
                .moe_log = 0,
                .graphs = @splat(@splat(null)),
            };
            self.stream = try cuda.Stream.create(.{ .non_blocking = true });
            errdefer release(self.stream.destroy());
            errdefer self.freeBuffers();

            for (&Model.kernel_info, &self.functions, 0..) |kernel, *function, index| {
                function.* = try modules[index % loaded].function(kernel.name);
            }

            self.registers = try cuda.memory.alloc(Model.registers_bytes);
            self.visits = try cuda.memory.alloc(std.mem.alignForward(u64, visits_bytes, runtime.layout.buffer_align));
            self.control = try cuda.memory.alloc(control_bytes);
            try cuda.memory.memsetD8(self.registers, 0, Model.registers_bytes);

            var table: [Model.visit_count]Model.Visit = undefined;
            Model.fillSharedDual(OwnModel, SharedModel, &table, own_weights, shared_weights, own_state, own_host_state);
            try cuda.memory.copyHtoD(self.visits, std.mem.asBytes(&table));
            const ctx: abi.Ctx = .{
                .visits = self.visits,
                .step = self.control,
                .registers = self.registers,
                .page_table = 0,
                .moe_log = 0,
            };
            try cuda.memory.copyHtoD(self.control + ctx_offset, std.mem.asBytes(&ctx));
            try self.reset();
            return self;
        }

        fn initImpl(comptime SharedModel: ?type, comptime share_all: bool, images: []const [:0]const u8, weights: []const u8, shared_weights: cuda.DevicePtr, shared_state: cuda.DevicePtr, shared_host_state: cuda.DevicePtr, shared_page_table: cuda.DevicePtr, options: Options) Error!Self {
            if (!share_all) std.debug.assert(weights.len <= Model.weights_bytes);
            std.debug.assert(images.len >= 1 and images.len <= max_images);
            const info = try cuda.memInfo();
            const needed_bytes: u64 = if (share_all)
                Model.registers_bytes + std.mem.alignForward(u64, visits_bytes, runtime.layout.buffer_align) + control_bytes
            else
                Model.device_bytes;
            if (info.used() + needed_bytes > options.vram_limit) return error.VramBudgetExceeded;

            var modules: [max_images]cuda.Module = undefined;
            var loaded: usize = 0;
            errdefer for (modules[0..loaded]) |module| release(module.unload());
            var jit_ms: f32 = 0;
            for (images) |image| {
                var error_log: [4096]u8 = undefined;
                var jit: cuda.Jit = .{ .error_log = &error_log };
                modules[loaded] = cuda.Module.loadPtx(image, &jit) catch |err| {
                    std.log.err("kernel image {d} rejected by the driver ({t}):\n{s}", .{ loaded, err, jit.errorText() });
                    return error.JitFailed;
                };
                loaded += 1;
                jit_ms += jit.wall_time_ms;
            }

            var self: Self = .{
                .modules = modules,
                .module_count = loaded,
                .stream = undefined,
                .functions = undefined,
                .mega_function = if (options.mega != null) try modules[0].function(Model.mega_name) else null,
                .mega = options.mega orelse .{ .workers = 1 },
                .sequence = options.sequence orelse .{ .workers = 1 },
                .weights = 0,
                .state = 0,
                .registers = 0,
                .visits = 0,
                .control = 0,
                .owns_weights = !share_all,
                .owns_state = !share_all,
                .owns_host_state = !share_all,
                .owns_page_table = !share_all,
                .jit_ms = jit_ms,
            };
            for (&Model.kernel_info, &self.functions, 0..) |kernel, *function, index| function.* = try modules[index % loaded].function(kernel.name);

            self.stream = try cuda.Stream.create(.{ .non_blocking = true });
            errdefer release(self.stream.destroy());
            errdefer self.freeBuffers();
            if (share_all) {
                self.weights = shared_weights;
                self.state = shared_state;
                self.host_state_dev = shared_host_state;
                self.page_table = shared_page_table;
            } else {
                self.weights = try cuda.memory.alloc(Model.weights_bytes);
                self.state = try cuda.memory.alloc(Model.state_bytes);
                if (comptime Model.host_state_bytes > 0) {
                    var hbuf = try cuda.memory.MappedHostBuffer.allocPageable(Model.host_state_bytes);
                    errdefer release(hbuf.deinit());
                    hbuf.touchZeroParallel(8);
                    const dev_ptr = try hbuf.registerDeviceMap();
                    self.host_state = hbuf;
                    self.host_state_dev = dev_ptr;
                }
                if (comptime Model.page_table_bytes > 0) {
                    self.page_table = try cuda.memory.alloc(Model.page_table_bytes);
                }
                if (comptime Model.moe_log_bytes > 0) {
                    self.moe_log = try cuda.memory.alloc(Model.moe_log_bytes);
                    try cuda.memory.memsetD8(self.moe_log, 0, Model.moe_log_bytes);
                }
            }
            self.registers = try cuda.memory.alloc(Model.registers_bytes);
            self.visits = try cuda.memory.alloc(std.mem.alignForward(u64, visits_bytes, runtime.layout.buffer_align));
            self.control = try cuda.memory.alloc(control_bytes);
            if (abi.clock.enabled) try cuda.memory.memsetD8(self.control, 0, control_bytes);

            if (!share_all) try cuda.memory.copyHtoD(self.weights, weights);
            var table: [Model.visit_count]Model.Visit = undefined;
            if (share_all) {
                Model.fillSharedAllWithHost(SharedModel.?, &table, shared_weights, shared_state, self.host_state_dev);
            } else if (SharedModel) |Parent| {
                Model.fillSharedWithHost(Parent, &table, self.weights, shared_weights, self.state, self.host_state_dev);
            } else {
                Model.fillWithHost(&table, self.weights, self.state, self.host_state_dev);
            }
            try cuda.memory.copyHtoD(self.visits, std.mem.asBytes(&table));
            const ctx: abi.Ctx = .{
                .visits = self.visits,
                .step = self.control,
                .registers = self.registers,
                .page_table = self.page_table,
                .moe_log = self.moe_log,
            };
            try cuda.memory.copyHtoD(self.control + ctx_offset, std.mem.asBytes(&ctx));
            try self.reset();
            return self;
        }

        /// Frees everything. Waits for queued work first.
        pub fn deinit(self: *Self) void {
            release(self.stream.synchronize());
            for (&self.graphs) |*by_level| {
                for (by_level) |*slot| {
                    if (slot.*) |exec| release(exec.destroy());
                    slot.* = null;
                }
            }
            self.freeBuffers();
            release(self.stream.destroy());
            for (self.modules[0..self.module_count]) |module| release(module.unload());
        }

        fn freeBuffers(self: *Self) void {
            if (self.owns_weights and self.weights != 0) release(cuda.memory.free(self.weights));
            self.weights = 0;
            if (self.owns_state and self.state != 0) release(cuda.memory.free(self.state));
            self.state = 0;
            if (self.owns_host_state) {
                if (self.host_state) |*hbuf| release(hbuf.deinit());
            }
            self.host_state = null;
            self.host_state_dev = 0;
            if (self.owns_page_table and self.page_table != 0) release(cuda.memory.free(self.page_table));
            self.page_table = 0;
            if (self.moe_log != 0) release(cuda.memory.free(self.moe_log));
            self.moe_log = 0;
            for ([_]*cuda.DevicePtr{ &self.registers, &self.visits, &self.control }) |ptr| {
                if (ptr.* != 0) release(cuda.memory.free(ptr.*));
                ptr.* = 0;
            }
        }

        /// Back to position 0 with empty state. Waits for queued work first.
        pub fn reset(self: *Self) Error!void {
            try self.stream.synchronize();
            if (self.owns_state) try cuda.memory.memsetD8(self.state, 0, Model.state_bytes);
            if (comptime Model.page_table_bytes > 0) {
                if (self.owns_page_table and self.page_table != 0) {
                    var row_buf: [Model.max_pages]u32 = undefined;
                    for (0..Model.max_pages) |p| row_buf[p] = @intCast(p);
                    const row_bytes: u64 = @as(u64, Model.max_pages) * @sizeOf(u32);
                    for (0..Model.sized_for.max_slots) |s| {
                        try cuda.memory.copyHtoD(self.page_table + @as(u64, s) * row_bytes, std.mem.sliceAsBytes(&row_buf));
                    }
                }
            }
            try cuda.memory.memsetD8(self.registers, 0, Model.registers_bytes);
            const step: abi.Step = .{ .rows = self.rows };
            try cuda.memory.copyHtoD(self.control, std.mem.asBytes(&step));
            self.barrier_base = 0;
            self.pos = 0;
            self.flags = 0;
            self.rope_delta = 0;
        }

        /// Queues one token step on the engine's stream. Does not wait.
        pub fn enqueue(self: *Self, mode: Mode) Error!void {
            const multi = (self.flags & abi.Step.flag_multi_client) != 0;
            if (Model.has_full_kv and !multi) {
                if (self.pos > Model.sized_for.max_ctx or Model.sized_for.max_ctx - self.pos < self.rows) {
                    return error.ContextExceeded;
                }
            }
            switch (mode) {
                .ops => try self.launchAll(.ops),
                .phases => try self.launchAll(.phases),
                .ops_graph => try (try self.graphFor(.ops)).launch(self.stream),
                .phases_graph => try (try self.graphFor(.phases)).launch(self.stream),
                .mega => {
                    try cuda.launch(self.mega_function.?, .{
                        .grid = .{ .x = self.mega.workers },
                        .block = .{ .x = self.mega.lanes },
                        .stream = self.stream,
                    }, .{ self.control + ctx_offset, self.barrier_base });
                    // Each CTA arrives once at each barrier of the step.
                    self.barrier_base +%= self.mega.workers *% Model.barriers_per_step;
                },
            }
            if (!multi) self.pos +|= self.rows;
        }

        /// Runs one token step and waits for it. A megakernel that gave up is
        /// reported; the buffers then need a `reset`.
        pub fn run(self: *Self, mode: Mode) Error!void {
            try self.enqueue(mode);
            try self.stream.synchronize();
            if (mode.level() == .phases and (try self.readStep()).abort != 0) return error.KernelGaveUp;
        }

        /// Token rows of the steps queued from now on, 1 to the model's
        /// `max_rows`. Graphs are cached per row count, so switching rows does
        /// not re-capture. Waits for queued work first.
        pub fn setRows(self: *Self, rows: u32) Error!void {
            std.debug.assert(rows >= 1 and rows <= Model.sized_for.max_rows);
            try self.stream.synchronize();
            if (rows == self.rows) return;
            try cuda.memory.copyHtoD(self.control + @offsetOf(abi.Step, "rows"), std.mem.asBytes(&rows));
            self.rows = rows;
        }

        /// Sets `rows` on the stream without blocking the host (`cuMemcpyHtoDAsync`).
        /// Safe whenever the previous queued step has already completed or does not
        /// overlap `Step.rows` (strict FIFO stream order guarantees visibility).
        pub fn setRowsAsync(self: *Self, rows: u32) Error!void {
            std.debug.assert(rows >= 1 and rows <= Model.sized_for.max_rows);
            if (rows == self.rows) return;
            self.rows = rows;
            try cuda.memory.copyHtoDAsync(self.control + @offsetOf(abi.Step, "rows"), std.mem.asBytes(&self.rows), self.stream);
        }

        /// Sets `pos` on the stream without blocking the host (`cuMemcpyHtoDAsync`).
        pub fn setPositionAsync(self: *Self, pos: u32) Error!void {
            if (Model.has_full_kv and pos > Model.sized_for.max_ctx) return error.ContextExceeded;
            self.pos = pos;
            try cuda.memory.copyHtoDAsync(self.control + @offsetOf(abi.Step, "pos"), std.mem.asBytes(&self.pos), self.stream);
        }

        /// Updates both `pos` and `rows` in a single 8-byte async copy on `self.stream`.
        pub fn setStepAsync(self: *Self, pos: u32, rows: u32) Error!void {
            comptime std.debug.assert(@offsetOf(abi.Step, "pos") == 0 and @offsetOf(abi.Step, "rows") == 4);
            std.debug.assert(rows >= 1 and rows <= Model.sized_for.max_rows);
            if (Model.has_full_kv and pos > Model.sized_for.max_ctx) return error.ContextExceeded;
            self.pos = pos;
            self.rows = rows;
            const pair = [2]u32{ pos, rows };
            try cuda.memory.copyHtoDAsync(self.control, std.mem.asBytes(&pair), self.stream);
        }

        /// Updates `abi.Step.flags` asynchronously on `self.stream` (e.g. toggling
        /// `abi.Step.flag_multi_client` between solo MTP and multi-client decode).
        pub fn setStepFlagsAsync(self: *Self, flags: u32) Error!void {
            if (flags == self.flags) return;
            self.flags = flags;
            try cuda.memory.copyHtoDAsync(self.control + @offsetOf(abi.Step, "flags"), std.mem.asBytes(&self.flags), self.stream);
        }

        /// Updates `abi.Step.rope_delta` asynchronously on `self.stream` (`#67`).
        pub fn setRopeDeltaAsync(self: *Self, delta: u32) Error!void {
            if (delta == self.rope_delta) return;
            self.rope_delta = delta;
            try cuda.memory.copyHtoDAsync(self.control + @offsetOf(abi.Step, "rope_delta"), std.mem.asBytes(&self.rope_delta), self.stream);
        }

        /// Writes logical-to-physical page entries for sequence slot `slot` starting
        /// at logical page `first_page` asynchronously on `self.stream`.
        pub fn writePageTableAsync(self: *Self, slot: u32, first_page: u32, pages: []const u32) Error!void {
            comptime std.debug.assert(Model.page_table_bytes > 0);
            if (slot >= Model.sized_for.max_slots or first_page > Model.max_pages or pages.len > Model.max_pages - first_page) {
                return error.ContextExceeded;
            }
            const offset = (@as(u64, slot) * Model.max_pages + first_page) * @sizeOf(u32);
            try cuda.memory.copyHtoDAsync(self.page_table + offset, std.mem.sliceAsBytes(pages), self.stream);
        }

        /// Validates per-row token positions against `max_ctx` in multi-client mode
        /// before uploading `"row_pos"` asynchronously (`#60`).
        pub fn writeRowPositionsAsync(self: *Self, positions: []const u32) Error!void {
            if (positions.len > Model.sized_for.max_rows) return error.ContextExceeded;
            if (comptime Model.has_full_kv) {
                for (positions) |pos| {
                    if (pos >= Model.sized_for.max_ctx) return error.ContextExceeded;
                }
            }
            try self.writeRowsAsync("row_pos", std.mem.sliceAsBytes(positions));
        }

        /// Device address of state slot `(layer, field)` inside this engine's VRAM
        /// (or host-mapped) state arena.
        pub fn statePtr(self: *const Self, comptime layer: ?u32, comptime field: []const u8) cuda.DevicePtr {
            const loc = comptime Model.findStateLoc(layer, field);
            return (if (comptime loc.is_host) self.host_state_dev else self.state) + loc.offset;
        }

        /// Sets the position of the next step, the state as it is. After a
        /// step whose last rows were computed on drafts that turned out
        /// wrong: the next step starts at the first row not kept and writes
        /// over what those rows left. Waits for queued work first.
        pub fn setPosition(self: *Self, pos: u32) Error!void {
            if (Model.has_full_kv and pos > Model.sized_for.max_ctx) return error.ContextExceeded;
            try self.stream.synchronize();
            try cuda.memory.copyHtoD(self.control + @offsetOf(abi.Step, "pos"), std.mem.asBytes(&pos));
            self.pos = pos;
        }

        /// Changes the grid of the sequence kernels. Waits for queued work
        /// first; the graphs of the fused plan are captured again on next use.
        pub fn setSequenceGrid(self: *Self, grid: SequenceGrid) Error!void {
            try self.stream.synchronize();
            for (&self.graphs[@backingInt(runtime.Level.phases)]) |*slot| {
                if (slot.*) |exec| release(exec.destroy());
                slot.* = null;
            }
            self.sequence = grid;
        }

        /// Waits for everything queued.
        pub fn wait(self: *Self) Error!void {
            try self.stream.synchronize();
        }

        fn launchAll(self: *Self, comptime level: runtime.Level) Error!void {
            for (comptime Model.launches(level)) |launch| try self.launchOne(launch);
        }

        fn launchOne(self: *Self, launch: runtime.layout.Launch) Error!void {
            const info = Model.kernel_info[launch.kernel];
            const lanes: u32 = if (info.sequence) self.sequence.lanes else info.lanes;
            // One group of `width` threads per item; a sequence has its grid.
            const threads = std.math.mul(u32, @max(1, info.items(self.rows)), info.width) catch return error.LaunchOverflow;
            const grid_x = if (info.sequence) self.sequence.workers else (threads - 1) / lanes + 1;
            try cuda.launch(self.functions[launch.kernel], .{
                .grid = .{ .x = grid_x },
                .block = .{ .x = lanes },
                .stream = self.stream,
            }, .{ self.control + ctx_offset, @as(u32, @intCast(launch.visit)) });
        }

        /// The graph of one step at `level` for `self.rows`, captured on first
        /// use. The step's position lives in device memory, so one capture
        /// serves every token.
        fn graphFor(self: *Self, comptime level: runtime.Level) Error!cuda.GraphExec {
            const slot = &self.graphs[@backingInt(level)][self.rows - 1];
            if (slot.*) |exec| return exec;
            const exec = try self.captureRange(level, 0, comptime Model.launches(level).len);
            slot.* = exec;
            return exec;
        }

        /// Captures `count` consecutive launches of `level` starting at `first`
        /// for `self.rows` into a standalone CUDA graph (caller owns it).
        pub fn captureRange(self: *Self, comptime level: runtime.Level, first: usize, count: usize) Error!cuda.GraphExec {
            try self.stream.beginCapture(.thread_local);
            self.enqueuePart(level, first, count) catch |err| {
                // Leave capture mode; the launch error is the one to report.
                const partial = self.stream.endCapture() catch return err;
                release(partial.destroy());
                return err;
            };
            const captured = try self.stream.endCapture();
            defer release(captured.destroy());
            std.debug.assert(try captured.nodeCount() == count);
            return try captured.instantiate(.{});
        }

        /// Launches a graph captured with `captureRange` that advances `Step.pos`
        /// by `self.rows` (e.g. a prefix that includes `advance` without logits).
        pub fn enqueueGraph(self: *Self, exec: cuda.GraphExec) Error!void {
            const multi = (self.flags & abi.Step.flag_multi_client) != 0;
            if (Model.has_full_kv and !multi) {
                if (self.pos > Model.sized_for.max_ctx or Model.sized_for.max_ctx - self.pos < self.rows) {
                    return error.ContextExceeded;
                }
            }
            try exec.launch(self.stream);
            if (!multi) self.pos +|= self.rows;
        }

        /// Runs a graph captured with `captureRange` and waits for completion.
        pub fn runGraph(self: *Self, exec: cuda.GraphExec) Error!void {
            try self.enqueueGraph(exec);
            try self.stream.synchronize();
        }

        /// Queues `count` consecutive launches of the plan at `level`,
        /// starting at launch `first`: one phase, or a few, for timing.
        pub fn enqueuePart(self: *Self, comptime level: runtime.Level, first: usize, count: usize) Error!void {
            for ((comptime Model.launches(level))[first..][0..count]) |launch| try self.launchOne(launch);
        }

        /// Queues launch `index` of the plan at `level`, `count` times in a
        /// row. For timing one operation: it runs on whatever the last step
        /// left, and an operation that works in place is applied `count`
        /// times, so the buffers need a `reset` afterwards.
        pub fn enqueueRepeated(self: *Self, comptime level: runtime.Level, index: usize, count: u32) Error!void {
            for (0..count) |_| try self.launchOne((comptime Model.launches(level))[index]);
        }

        /// Moves to position `pos` without decoding up to it: the state keeps
        /// whatever it holds. For timing a step at a given context length;
        /// the values computed there mean nothing. Waits for queued work first.
        pub fn seek(self: *Self, pos: u32) Error!void {
            if (Model.has_full_kv and pos > Model.sized_for.max_ctx) return error.ContextExceeded;
            var step = try self.readStep();
            step.pos = pos;
            try cuda.memory.copyHtoD(self.control, std.mem.asBytes(&step));
            self.pos = pos;
        }

        /// Writes row 0 of a register (inputs of a probe, token ids). Waits
        /// for queued work first.
        pub fn writeRegister(self: *Self, comptime name: []const u8, data: []const u8) Error!void {
            const info = comptime Model.register(name);
            std.debug.assert(data.len == info.row_bytes);
            try self.stream.synchronize();
            try cuda.memory.copyHtoD(self.registers + info.offset, data);
        }

        /// Zeroes every register. A step writes what it reads, so this
        /// changes no result; it is for comparing the registers of two runs,
        /// which otherwise keep what earlier steps left where a step writes
        /// only part of a row. Waits for queued work first.
        pub fn clearRegisters(self: *Self) Error!void {
            try self.stream.synchronize();
            try cuda.memory.memsetD8(self.registers, 0, Model.registers_bytes);
        }

        /// Writes the first rows of a register, as many as `data` holds.
        /// Waits for queued work first.
        pub fn writeRows(self: *Self, comptime name: []const u8, data: []const u8) Error!void {
            const info = comptime Model.register(name);
            std.debug.assert(data.len % info.row_bytes == 0 and data.len <= info.row_bytes * Model.sized_for.max_rows);
            try self.stream.synchronize();
            try cuda.memory.copyHtoD(self.registers + info.offset, data);
        }

        /// Writes the first rows of a register asynchronously on `self.stream`
        /// (no host sync; caller must keep `data` alive until the next stream sync).
        pub fn writeRowsAsync(self: *Self, comptime name: []const u8, data: []const u8) Error!void {
            const info = comptime Model.register(name);
            std.debug.assert(data.len % info.row_bytes == 0 and data.len <= info.row_bytes * Model.sized_for.max_rows);
            try cuda.memory.copyHtoDAsync(self.registers + info.offset, data, self.stream);
        }

        /// Writes contiguous rows starting at `first_row` of register `name`
        /// asynchronously on `self.stream` (used to inject image embeddings into `embd`).
        pub fn writeRowSliceAsync(self: *Self, comptime name: []const u8, first_row: u32, data: []const u8) Error!void {
            const info = comptime Model.register(name);
            std.debug.assert(data.len % info.row_bytes == 0);
            const byte_off = @as(u64, first_row) * info.row_bytes;
            std.debug.assert(byte_off + data.len <= info.row_bytes * Model.sized_for.max_rows);
            try cuda.memory.copyHtoDAsync(self.registers + info.offset + byte_off, data, self.stream);
        }

        /// Clears the clock table: what `printClock` shows is what ran since.
        /// Waits for queued work first. Nothing without `-Dclock=true`.
        pub fn resetClock(self: *Self) Error!void {
            if (!abi.clock.enabled) return;
            try self.stream.synchronize();
            try cuda.memory.memsetD8(self.control + abi.clock.offset, 0, clock_bytes);
        }

        /// Prints the clock table, one line per kernel that ran since the
        /// last `resetClock`: `clock <symbol> <phase> [<stages>,] <words>`,
        /// the words as `abi.clock` lays them out, in cycles of the SM
        /// clock. `tools/clock_table.py` reads the lines. Waits for queued
        /// work first. Nothing without `-Dclock=true`.
        pub fn printClock(self: *Self) Error!void {
            if (!abi.clock.enabled) return;
            const stages = comptime blk: {
                @setEvalBranchQuota(10_000_000);
                var names: [Model.kernels.len][]const u8 = undefined;
                for (Model.kernels, 0..) |kernel, index| {
                    var joined: []const u8 = "";
                    for (kernel.phase.stages) |stage| joined = joined ++ stage.name ++ ",";
                    names[index] = joined;
                }
                const done = names;
                break :blk done;
            };
            try self.stream.synchronize();
            const slots = abi.clock.slots;
            const chunk = 64;
            var words: [chunk * slots]u64 = undefined;
            var first: usize = 0;
            while (first < Model.kernels.len) : (first += chunk) {
                const count = @min(chunk, Model.kernels.len - first);
                try cuda.memory.copyDtoH(std.mem.sliceAsBytes(words[0 .. count * slots]), self.control + abi.clock.offset + first * slots * @sizeOf(u64));
                for (0..count) |offset| {
                    const row = words[offset * slots ..][0..slots];
                    if (row[0] == 0 and row[4] == 0) continue;
                    const kernel = Model.kernel_info[first + offset];
                    // zlinter-disable-next-line no_debug_print - -Dclock=true cycle table for tools/clock_table.py
                    std.debug.print("clock {s} {s} [{s}]", .{ kernel.name, kernel.phase, stages[first + offset] });
                    // zlinter-disable-next-line no_debug_print - -Dclock=true cycle table for tools/clock_table.py
                    for (row) |word| std.debug.print(" {d}", .{word});
                    // zlinter-disable-next-line no_debug_print - -Dclock=true cycle table for tools/clock_table.py
                    std.debug.print("\n", .{});
                }
            }
        }

        /// Reads the device's step state. Waits for queued work first.
        pub fn readStep(self: *Self) Error!abi.Step {
            try self.stream.synchronize();
            var step: abi.Step = undefined;
            try cuda.memory.copyDtoH(std.mem.asBytes(&step), self.control);
            return step;
        }

        /// Reads row 0 of a register. Waits for queued work first.
        pub fn readRegister(self: *Self, comptime name: []const u8, out: []f32) Error!void {
            const info = comptime Model.register(name);
            std.debug.assert(out.len * @sizeOf(f32) == info.row_bytes);
            try self.stream.synchronize();
            try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out), self.registers + info.offset);
        }

        /// Device address of row `row` of register `name`, for device-to-device
        /// copies between engines (e.g. backbone `res_hc` to MTP `mtp_h`).
        pub fn registerPtr(self: *const Self, comptime name: []const u8, row: u32) cuda.DevicePtr {
            const info = comptime Model.register(name);
            std.debug.assert(row < Model.sized_for.max_rows);
            return self.registers + info.offset + @as(u64, row) * info.row_bytes;
        }

        /// Reads the first rows of an integer register, as many as `out` holds.
        /// Queues the D2H DMA on `self.stream` immediately behind queued work
        /// before waiting, eliminating the extra host-wake round trip.
        pub fn readInts(self: *Self, comptime name: []const u8, out: []u32) Error!void {
            const info = comptime Model.register(name);
            const bytes = std.mem.sliceAsBytes(out);
            std.debug.assert(bytes.len % info.row_bytes == 0 and bytes.len <= info.row_bytes * Model.sized_for.max_rows);
            try cuda.memory.copyDtoHAsync(bytes, self.registers + info.offset, self.stream);
            try self.stream.synchronize();
        }

        /// Reads the first rows of a register, as many as `out` holds. Waits
        /// for queued work first.
        pub fn readRows(self: *Self, comptime name: []const u8, out: []f32) Error!void {
            const info = comptime Model.register(name);
            const bytes = std.mem.sliceAsBytes(out);
            std.debug.assert(bytes.len % info.row_bytes == 0 and bytes.len <= info.row_bytes * Model.sized_for.max_rows);
            try self.stream.synchronize();
            try cuda.memory.copyDtoH(bytes, self.registers + info.offset);
        }

        /// Reads the MoE routing log (`u32[n_layer][max_rows][top_k]`) written by
        /// the last step when `elastic_vram` is enabled.
        pub fn readMoeLog(self: *Self, out: []u32) Error!void {
            std.debug.assert(self.moe_log != 0);
            const bytes = std.mem.sliceAsBytes(out);
            std.debug.assert(bytes.len <= Model.moe_log_bytes);
            try cuda.memory.copyDtoHAsync(bytes, self.moe_log, self.stream);
            try self.stream.synchronize();
        }

        /// Reads the whole state arena. Waits for queued work first.
        pub fn readState(self: *Self, out: []u8) Error!void {
            std.debug.assert(out.len == Model.state_bytes);
            try self.stream.synchronize();
            try cuda.memory.copyDtoH(out, self.state);
        }
    };
}

/// Cleanup paths cannot fail upwards; a failed release is logged as an error.
fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

test {
    _ = hybrid_moe_cache;
}
