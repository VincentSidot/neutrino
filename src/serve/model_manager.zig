//! Dynamic multi-model lifecycle manager (`ModelManagerBackend`) for the
//! Neutrino Unified AI Daemon (`#148`).
//!
//! Owns a single `VramArbiter`, a daemon-level `cuda.Context` (persistent when
//! GPU auxiliaries are configured, or created/destroyed lazily for literal
//! `0.00 MiB` VRAM when idle without GPU auxiliaries), and at most ONE active
//! LLM backend (`unloaded | nemochonk | qwen4`).
//!
//! Guarantees:
//! - Strict unload-before-load serialization (`lifecycle_mu`) so peak VRAM
//!   never doubles on a 24 GiB RTX 3090 (`<= 22 GiB` Hyprland safety).
//! - Explicit Linux `posix_fadvise(POSIX_FADV_DONTNEED)` page-cache drop on
//!   unloaded model shards/GGUF files so 46 GiB NemoChonk + 21 GiB Qwen4 never
//!   thrash a 64 GiB host RAM machine.
//! - Scoped `ModelLease` (`ensureModelLoaded` / `releaseModel`) pinning active
//!   requests against concurrent unload/swap.
//! - `GET` endpoints (`/health`, `/v1/models`, `/models`, `/v1/metrics`,
//!   `/v1/vram/status`) NEVER trigger autoload.
//! - Automatic idle LLM unload after `daemon.idle_unload_s` while keeping CPU
//!   and GPU auxiliary engines (STT/TTS/Jev/ImageGen/RAG/Guard) alive.

const std = @import("std");
const builtin = @import("builtin");
const log = std.log.scoped(.model_manager);
const cuda = @import("cuda");
const l3_cache = @import("l3_cache");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const weights = @import("weights");
const common = @import("common.zig");
const hub_mod = @import("hub.zig");
const scheduler = @import("scheduler.zig");
const metrics = @import("metrics.zig");
const progress = @import("progress.zig");
const openai = @import("openai.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const daemon_config = @import("daemon_config.zig");
const control_http = @import("control_http.zig");
const llm_backend = @import("llm_backend.zig");
const model_defaults = @import("model_defaults.zig");
const nemochonk_backend = @import("nemochonk_backend.zig");
const glimmer_backend = @import("glimmer_backend.zig");
const glimmer = @import("glimmer");

const Allocator = std.mem.Allocator;
const LlmBackend = llm_backend.LlmBackend;
const ModelOpError = llm_backend.ModelOpError;

/// Embedded GPU kernel images forwarded from `src/serve/main.zig` for Qwen4 hot-loads.
pub const KernelImages = struct {
    main: []const [:0]const u8 = &.{},
    mtp: ?[]const [:0]const u8 = null,
    prefill: ?[]const [:0]const u8 = null,
    vision: ?[:0]const u8 = null,
};

/// Initialization options for `ModelManagerBackend`.
pub const InitOptions = struct {
    /// Base HTTP/hub configuration forwarded when spawning Qwen4's `MultiClientHub`.
    http_config: hub_mod.Config = .{},
    /// Keep one daemon-level CUDA context alive across LLM unloads (required when GPU
    /// auxiliary engines such as STT/TTS/Jev/ImageGen/RAG are configured).
    persistent_cuda: bool = false,
    /// Enable real CUDA initialization (set `false` in host-only CPU unit tests).
    enable_cuda: bool = true,
    /// Terminate the daemon process with exit code `1` upon detecting a sticky CUDA
    /// context poison error (`IllegalAddress`, etc.) so `systemd` (`Restart=on-failure`)
    /// immediately recovers a clean GPU context instead of staying wedged (`#168`).
    exit_on_cuda_poison: bool = true,
};

/// Errors returned while constructing `ModelManagerBackend`.
pub const Error = error{
    OutOfMemory,
} || cuda.Error;

const Qwen4Slot = if (scheduler.is_multi_client) struct {
    sched: scheduler.ContinuousScheduler,
    hub: hub_mod.MultiClientHub,
    adapter: llm_backend.MultiClientAdapter,
    loop_thread: std.Thread,
    ctx: cuda.Context,

    fn loopMain(self: *@This()) void {
        self.ctx.setCurrent() catch |err| {
            log.err("qwen4 scheduler thread setCurrent failed: {t}", .{err});
            return;
        };
        self.hub.runSchedulerLoop();
    }

    fn stopAndDeinit(self: *@This(), gpa: Allocator) void {
        self.hub.stopping.store(true, .release);
        self.hub.mu.lockUncancelable(self.hub.io);
        self.hub.cond.signal(self.hub.io);
        self.hub.mu.unlock(self.hub.io);
        self.loop_thread.join();

        self.ctx.setCurrent() catch |err| {
            log.warn("qwen4 deinit setCurrent failed: {t}", .{err});
        };
        self.hub.deinit();
        self.sched.deinit();
        gpa.destroy(self);
    }
} else struct {
    fn stopAndDeinit(_: *@This(), _: Allocator) void {
        // Multi-client Qwen4 slot is compiled out when `-Dmax-slots=1`.
    }
};

const ActiveLlm = union(enum) {
    unloaded,
    nemochonk: *nemochonk_backend.NemoChonkBackend,
    qwen4: *Qwen4Slot,
    glimmer: *glimmer_backend.GlimmerBackend,
    custom: LlmBackend,

    fn asBackend(self: ActiveLlm) ?LlmBackend {
        return switch (self) {
            .unloaded => null,
            .nemochonk => |nc| nc.asLlmBackend(),
            .qwen4 => |q| if (comptime scheduler.is_multi_client) q.adapter.asLlmBackend() else null,
            .glimmer => |gl| gl.asLlmBackend(),
            .custom => |b| b,
        };
    }
};

/// Multi-model daemon backend implementing `LlmBackend` with hot load/unload/swap,
/// shared `VramArbiter`, idle auto-unload, and Linux page-cache reclamation (`#148`).
pub const ModelManagerBackend = struct {
    gpa: Allocator,
    io: std.Io,
    loaded: *const daemon_config.LoadedDaemonConfig,
    kernels: KernelImages,
    http_config: hub_mod.Config,
    persistent_cuda: bool,
    enable_cuda: bool,
    exit_on_cuda_poison: bool,
    cuda_poisoned: std.atomic.Value(bool) = .init(false),

    ctx: ?cuda.Context = null,
    arbiter: vram_arbiter.VramArbiter,
    metrics_store: metrics.MetricsStore,
    /// Daemon-scoped L3 NVMe `KeyRing` surviving LLM unloads and hot-swaps (`#160`).
    kv_key_ring: l3_cache.KeyRing,

    /// Serializes all load/unload/swap transitions (never held during HTTP streaming).
    lifecycle_mu: std.Io.Mutex = .init,
    /// Guards short metadata & reference-count accesses (`active`, `in_flight`, `loading_id`).
    state_mu: std.Io.Mutex = .init,
    idle_cond: std.Io.Condition = .init,

    active: ActiveLlm = .unloaded,
    active_id: ?[]const u8 = null,
    active_preset: ?*const daemon_config.ModelPreset = null,
    loading_id: ?[]const u8 = null,
    in_flight: u32 = 0,
    last_activity_ms: i64 = 0,
    /// Atomic weight-loading progress shared with concurrent waiters (`#188`).
    load_done_bytes: std.atomic.Value(u64) = .init(0),
    load_total_bytes: std.atomic.Value(u64) = .init(0),
    /// Structured details of the most recent model-load VRAM refusal (`#191`).
    last_vram_refusal: ?vram_arbiter.VramLoadRefusal = null,
    /// Optional host-only test hook simulating model load without CUDA (`#188`).
    testLoadFn: ?*const fn (ctx: *anyopaque, preset: *const daemon_config.ModelPreset, on_bytes: progress.ByteProgressHook) ModelOpError!LlmBackend = null,
    test_load_ctx: ?*anyopaque = null,
    /// Optional host-only test override for minimum preset VRAM check (`0` = use built-in estimator, `#191`).
    test_preset_min_vram_mib: u64 = 0,

    const vtable: LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .vramBreakdown = vramBreakdownImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillDeltaImpl,
        .prefillMultimodal = prefillMultimodalImpl,
        .arbiter = arbiterImpl,
        .vramStatus = vramStatusImpl,
        .elasticStatus = elasticStatusImpl,
        .resizeElastic = resizeElasticImpl,
        .applyVramPolicy = applyVramPolicyImpl,
        .applyVramWorkflows = applyVramWorkflowsImpl,
        .wantsAutoVramWatchdog = wantsWatchdogImpl,
        .tickAutoVram = tickAutoVramImpl,
        .metricsStore = metricsStoreImpl,
        .runControl = runControlImpl,
        .cancelActive = cancelActiveImpl,
        .qwen4Tokenizer = qwen4TokenizerImpl,
        .scoreVision = scoreVisionImpl,
        .scoreVisionBatch = scoreVisionBatchImpl,
        .listModelsJson = listModelsJsonImpl,
        .loadModel = loadModelImpl,
        .unloadModel = unloadModelImpl,
        .ensureModelLoaded = ensureModelLoadedImpl,
        .ensureModelLoadedWithProgress = ensureModelLoadedWithProgressImpl,
        .checkModelTarget = checkModelTargetImpl,
        .releaseModel = releaseModelImpl,
        .lastVramLoadRefusal = lastVramLoadRefusalImpl,
        .hasHook = hasHookImpl,
    };

    /// Creates a heap-allocated `ModelManagerBackend` (stable pointer for `VramArbiter`
    /// and `AuxEngines`). Starts completely unloaded (`0 MiB` LLM VRAM).
    pub fn init(
        gpa: Allocator,
        io: std.Io,
        loaded: *const daemon_config.LoadedDaemonConfig,
        kernels: KernelImages,
        opts: InitOptions,
    ) Error!*ModelManagerBackend {
        var ctx: ?cuda.Context = null;
        if (opts.persistent_cuda and opts.enable_cuda) {
            try cuda.init();
            const dev = try cuda.Device.get(0);
            ctx = try cuda.Context.create(dev, .{});
        }
        errdefer if (ctx) |*c| c.destroy() catch |err| log.warn("daemon ctx destroy failed: {t}", .{err});

        const self = try gpa.create(ModelManagerBackend);
        errdefer gpa.destroy(self);

        var arb = vram_arbiter.VramArbiter.init(io, loaded.daemon.vram_ceiling);
        arb.configureAutoVram(loaded.daemon.auto_vram, loaded.daemon.vram_ceiling, loaded.daemon.vram_max, 512, 2_000);

        self.* = .{
            .gpa = gpa,
            .io = io,
            .loaded = loaded,
            .kernels = kernels,
            .http_config = opts.http_config,
            .persistent_cuda = opts.persistent_cuda,
            .enable_cuda = opts.enable_cuda,
            .exit_on_cuda_poison = opts.exit_on_cuda_poison,
            .ctx = ctx,
            .arbiter = arb,
            .metrics_store = metrics.MetricsStore.init(io),
            .kv_key_ring = l3_cache.KeyRing.init(io, loaded.daemon.kv_require_key),
        };
        if (self.ctx != null) {
            self.arbiter.setMemInfoHook(self.daemonMemInfoHook());
            self.arbiter.refreshCardMem();
        }
        return self;
    }

    /// Unloads any resident LLM, destroys owned CUDA context, zeroizes L3 keys, and frees the manager.
    pub fn deinit(self: *ModelManagerBackend) void {
        self.unloadModel(null, true) catch |err| {
            log.warn("model_manager deinit unload failed: {t}", .{err});
        };
        self.kv_key_ring.deinit();
        if (self.ctx) |*c| {
            c.destroy() catch |err| log.warn("daemon ctx destroy failed: {t}", .{err});
            self.ctx = null;
        }
        self.gpa.destroy(self);
    }

    /// Returns the daemon's persistent L3 NVMe `KeyRing` (`#160`).
    pub fn kvKeyRing(self: *ModelManagerBackend) *l3_cache.KeyRing {
        return &self.kv_key_ring;
    }

    /// Returns the polymorphic `LlmBackend` handle for `serveHttp`.
    pub fn asLlmBackend(self: *ModelManagerBackend) LlmBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    /// Returns the daemon's sovereign `VramArbiter` (shared with `AuxEngines` & `DmaWorker`).
    pub fn activeArbiter(self: *ModelManagerBackend) *vram_arbiter.VramArbiter {
        return &self.arbiter;
    }

    /// Returns the daemon's persistent CUDA context if already created.
    pub fn cudaContext(self: *const ModelManagerBackend) ?cuda.Context {
        return self.ctx;
    }

    /// Returns the currently loaded preset ID, or `null` when unloaded.
    pub fn activeModelId(self: *ModelManagerBackend) ?[]const u8 {
        self.state_mu.lockUncancelable(self.io);
        defer self.state_mu.unlock(self.io);
        return self.active_id;
    }

    /// Returns true once a sticky CUDA context fault (`IllegalAddress`, etc.) was observed (`#168`).
    pub fn isCudaPoisoned(self: *const ModelManagerBackend) bool {
        return self.cuda_poisoned.load(.acquire);
    }

    /// Inspects `err` for a sticky CUDA context poison fault (`#168`).
    /// When detected, latches `cuda_poisoned`, logs an actionable fatal diagnostic,
    /// and exits non-zero when `exit_on_cuda_poison` is enabled so `systemd`
    /// (`Restart=on-failure`) restarts with a clean GPU context and zero leaked VRAM.
    pub fn observeCudaError(self: *ModelManagerBackend, where: []const u8, err: anyerror) bool {
        if (!cuda.isContextPoisonError(err)) return false;
        const first = !self.cuda_poisoned.swap(true, .acq_rel);
        if (first) {
            if (self.exit_on_cuda_poison) {
                log.err(
                    "FATAL cuda_context_poisoned during {s}: {t} — CUDA context is unrecoverable; daemon must restart to release VRAM",
                    .{ where, err },
                );
            } else {
                log.warn(
                    "cuda_context_poisoned during {s}: {t} — CUDA context latched poisoned (exit suppressed)",
                    .{ where, err },
                );
            }
        }
        if (self.exit_on_cuda_poison) {
            // Bypass C/CUDA atexit hooks that can deadlock on a poisoned context.
            if (comptime builtin.os.tag == .linux) {
                std.os.linux.exit_group(1);
            } else {
                std.process.exit(1);
            }
        }
        return true;
    }

    /// Updates `http_config` after `AuxEngines` are initialized (so Qwen4 hub inherits aux handles).
    pub fn setHttpConfig(self: *ModelManagerBackend, cfg: hub_mod.Config) void {
        self.http_config = cfg;
    }

    fn cast(ptr: *anyopaque) *ModelManagerBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn nowMs(self: *const ModelManagerBackend) i64 {
        return @intCast(@divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds, std.time.ns_per_ms));
    }

    /// Returns true if the active LLM has been idle long enough to trigger `idle_unload_s`.
    pub fn shouldIdleUnload(active_loaded: bool, in_flight: u32, last_activity_ms: i64, now_ms: i64, idle_unload_s: u64) bool {
        if (!active_loaded or in_flight > 0 or idle_unload_s == 0 or last_activity_ms <= 0) return false;
        const limit_ms: i64 = @intCast(@min(idle_unload_s, @as(u64, std.math.maxInt(i64) / 1000)) * 1000);
        return now_ms - last_activity_ms >= limit_ms;
    }

    /// Loads or hot-swaps to `id` (strictly unloading any previous LLM first).
    pub fn loadModel(self: *ModelManagerBackend, id: []const u8) ModelOpError!void {
        const preset = self.loaded.findModel(id) orelse return error.UnknownModel;
        self.lifecycle_mu.lockUncancelable(self.io);
        defer self.lifecycle_mu.unlock(self.io);
        return self.loadModelLockedLifecycleWithProgress(preset, null);
    }

    /// Unloads the active LLM (optionally matching `id`; cancels active requests when `force=true`).
    pub fn unloadModel(self: *ModelManagerBackend, id: ?[]const u8, force: bool) ModelOpError!void {
        self.lifecycle_mu.lockUncancelable(self.io);
        defer self.lifecycle_mu.unlock(self.io);
        return self.unloadModelLockedLifecycle(id, force, null);
    }

    const LoadProgressRelay = struct {
        mgr: *ModelManagerBackend,
        prog: ?*progress.RequestProgress,

        fn onBytes(raw: *anyopaque, done: u64, total: u64) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.mgr.load_done_bytes.store(done, .release);
            self.mgr.load_total_bytes.store(total, .release);
            if (self.prog) |p| p.loadBytes(done, total);
        }

        fn asProgressHook(self: *@This()) progress.ByteProgressHook {
            return .{ .ctx = self, .onBytesFn = onBytes };
        }
        fn asCudaHook(self: *@This()) cuda.transfer.ByteProgressHook {
            return .{ .ctx = self, .onBytesFn = onBytes };
        }
        fn asArenaHook(self: *@This()) weights.arena.ByteProgressHook {
            return .{ .ctx = self, .onBytesFn = onBytes };
        }
    };

    fn loadModelLockedLifecycleWithProgress(
        self: *ModelManagerBackend,
        preset: *const daemon_config.ModelPreset,
        prog: ?*progress.RequestProgress,
    ) ModelOpError!void {
        if (self.isCudaPoisoned()) return error.CudaContextPoisoned;
        self.state_mu.lockUncancelable(self.io);
        if (self.active != .unloaded and self.active_id != null and std.mem.eql(u8, self.active_id.?, preset.id)) {
            self.last_activity_ms = self.nowMs();
            self.state_mu.unlock(self.io);
            return;
        }
        const need_unload = self.active != .unloaded;
        const old_id = self.active_id;
        self.state_mu.unlock(self.io);

        // Pre-flight VRAM check BEFORE unloading any active model so a refusal changes nothing (`#191`).
        const live_bounds = self.arbiter.livePolicyBounds();
        const min_need_mib = self.estimatePresetMinVramMib(preset, live_bounds.moe_min_mib);
        const pre_status = self.arbiter.statusSnapshot();
        var pinned_aux_mib: u64 = 0;
        for (pre_status.resources) |r| {
            if (!r.id.isLlm() and r.mode == .pinned) pinned_aux_mib += r.vram_bytes >> 20;
        }
        const non_llm_mib = pre_status.other_vram_mib + pinned_aux_mib;
        if (min_need_mib > 0 and non_llm_mib + min_need_mib > live_bounds.ceiling_mib) {
            self.recordVramRefusal(preset.id, min_need_mib, non_llm_mib, live_bounds.ceiling_mib);
            return error.VramLimitExceeded;
        }

        if (need_unload) {
            if (prog) |p| p.room(old_id);
            self.arbiter.setSwapInProgress(true);
            try self.unloadModelLockedLifecycle(null, false, preset);
        }
        defer self.arbiter.setSwapInProgress(false);

        if (self.isCudaPoisoned()) return error.CudaContextPoisoned;
        var relay: LoadProgressRelay = .{ .mgr = self, .prog = prog };
        self.load_done_bytes.store(0, .release);
        self.load_total_bytes.store(0, .release);

        if (self.testLoadFn) |tf| {
            self.state_mu.lockUncancelable(self.io);
            self.loading_id = preset.id;
            self.state_mu.unlock(self.io);
            errdefer {
                self.state_mu.lockUncancelable(self.io);
                self.loading_id = null;
                self.state_mu.unlock(self.io);
            }
            const custom_b = try tf(self.test_load_ctx.?, preset, relay.asProgressHook());
            self.state_mu.lockUncancelable(self.io);
            self.active = .{ .custom = custom_b };
            self.active_id = preset.id;
            self.active_preset = preset;
            self.loading_id = null;
            self.last_activity_ms = self.nowMs();
            self.state_mu.unlock(self.io);
            return;
        }
        if (!self.enable_cuda) return error.LoadFailed;

        self.state_mu.lockUncancelable(self.io);
        self.loading_id = preset.id;
        self.state_mu.unlock(self.io);
        self.arbiter.setModelState(null, preset.id);
        errdefer {
            self.state_mu.lockUncancelable(self.io);
            self.loading_id = null;
            self.state_mu.unlock(self.io);
            self.arbiter.setElasticHook(null);
            self.arbiter.setKvElasticHook(null);
            self.arbiter.setLlmFootprintHook(null);
            self.arbiter.unregister(.vision);
            self.arbiter.setModelState(null, null);
            if (self.ctx != null) {
                self.arbiter.setMemInfoHook(self.daemonMemInfoHook());
                self.arbiter.refreshCardMem();
            }
        }

        // Check host RAM headroom before loading a multi-gigabyte model.
        const ram = control_http.readSystemRamMib(self.io);
        const free_ram_mib = ram.total_mib -| ram.used_mib;
        if (ram.total_mib > 0 and free_ram_mib < self.loaded.daemon.ram_min_free_mib) {
            log.warn("host free RAM ({d} MiB) is below ram_min_free_mib ({d} MiB) before loading {s}", .{
                free_ram_mib,
                self.loaded.daemon.ram_min_free_mib,
                preset.id,
            });
        }

        // Ensure daemon CUDA context exists (lazy when !persistent_cuda).
        const ctx = self.ensureCudaContext() catch |err| {
            log.err("daemon CUDA context init failed: {t}", .{err});
            if (self.observeCudaError("ensureCudaContext", err)) return error.CudaContextPoisoned;
            return error.LoadFailed;
        };
        ctx.setCurrent() catch |err| {
            log.err("daemon CUDA setCurrent failed: {t}", .{err});
            if (self.observeCudaError("loadModel.setCurrent", err)) return error.CudaContextPoisoned;
            return error.LoadFailed;
        };

        log.info("daemon loading model '{s}' ({s}) under ceiling={d} MiB...", .{ preset.id, preset.arch.name(), live_bounds.ceiling_mib });
        const t0 = self.nowMs();
        const new_active: ActiveLlm = switch (preset.arch) {
            .nemochonk => |nc| self.initNemoChonk(preset, nc, ctx, live_bounds, relay.asCudaHook()) catch |err| {
                log.err("failed to load NemoChonk preset '{s}': {t}", .{ preset.id, err });
                if (self.observeCudaError("initNemoChonk", err)) return error.CudaContextPoisoned;
                self.maybeDestroyLazyContext();
                if (err == error.VramLimitExceeded) {
                    self.recordVramRefusal(preset.id, min_need_mib, non_llm_mib, live_bounds.ceiling_mib);
                    return error.VramLimitExceeded;
                }
                return error.LoadFailed;
            },
            .qwen4 => |q4| self.initQwen4(preset, q4, ctx, live_bounds, relay.asArenaHook()) catch |err| {
                log.err("failed to load Qwen4 preset '{s}': {t}", .{ preset.id, err });
                if (self.observeCudaError("initQwen4", err)) return error.CudaContextPoisoned;
                self.maybeDestroyLazyContext();
                if (err == error.VramLimitExceeded) {
                    self.recordVramRefusal(preset.id, min_need_mib, non_llm_mib, live_bounds.ceiling_mib);
                    return error.VramLimitExceeded;
                }
                return error.LoadFailed;
            },
            .glimmer => |gl| self.initGlimmer(preset, gl, ctx, live_bounds, relay.asCudaHook()) catch |err| {
                log.err("failed to load Muse-Glimmer preset '{s}': {t}", .{ preset.id, err });
                if (self.observeCudaError("initGlimmer", err)) return error.CudaContextPoisoned;
                self.maybeDestroyLazyContext();
                if (err == error.VramLimitExceeded) {
                    self.recordVramRefusal(preset.id, min_need_mib, non_llm_mib, live_bounds.ceiling_mib);
                    return error.VramLimitExceeded;
                }
                return error.LoadFailed;
            },
        };

        const elapsed_s = @as(f64, @floatFromInt(@max(@as(i64, 0), self.nowMs() - t0))) / 1000.0;
        self.state_mu.lockUncancelable(self.io);
        self.active = new_active;
        self.active_id = preset.id;
        self.active_preset = preset;
        self.loading_id = null;
        self.last_activity_ms = self.nowMs();
        self.state_mu.unlock(self.io);
        self.arbiter.setModelState(preset.id, null);

        log.info("daemon loaded model '{s}' in {d:.2}s", .{ preset.id, elapsed_s });
    }

    fn unloadModelLockedLifecycle(
        self: *ModelManagerBackend,
        id: ?[]const u8,
        force: bool,
        incoming_preset: ?*const daemon_config.ModelPreset,
    ) ModelOpError!void {
        if (id) |want_id| {
            if (want_id.len > 0 and self.loaded.findModel(want_id) == null) {
                return error.UnknownModel;
            }
        }

        self.state_mu.lockUncancelable(self.io);
        if (self.active == .unloaded) {
            self.state_mu.unlock(self.io);
            return;
        }
        if (id) |want_id| {
            if (want_id.len > 0) {
                if (self.active_id) |cur| {
                    if (!std.mem.eql(u8, cur, want_id)) {
                        self.state_mu.unlock(self.io);
                        return;
                    }
                }
            }
        }
        if (self.in_flight > 0) {
            if (!force) {
                self.state_mu.unlock(self.io);
                return error.ModelBusy;
            }
            if (self.active.asBackend()) |b| _ = b.cancelActive();
            while (self.in_flight > 0) {
                self.idle_cond.waitUncancelable(self.io, &self.state_mu);
            }
        }
        const old = self.active;
        const old_id = self.active_id;
        self.active = .unloaded;
        self.active_id = null;
        self.active_preset = null;
        self.state_mu.unlock(self.io);

        const t0 = self.nowMs();
        switch (old) {
            .unloaded => {},
            .nemochonk => |nc| nc.deinit(),
            .qwen4 => |q| q.stopAndDeinit(self.gpa),
            .glimmer => |gl| gl.deinit(),
            .custom => {},
        }

        // Reclaim Linux file page cache of unloaded weights when host RAM headroom requires it (`#205`).
        if (old_id) |oid| {
            if (self.loaded.findModel(oid)) |preset| {
                adviseDontNeedPreset(self.gpa, self.io, preset, incoming_preset, self.loaded.daemon.ram_min_free_mib);
            }
        }

        // Detach LLM-specific hooks and clear `.vision` so unloaded models never report stale VRAM (`#174`, `#190`).
        self.arbiter.setElasticHook(null);
        self.arbiter.setKvElasticHook(null);
        self.arbiter.setLlmFootprintHook(null);
        self.arbiter.unregister(.vision);
        self.arbiter.setModelState(null, null);
        if (self.ctx != null) {
            self.arbiter.setMemInfoHook(self.daemonMemInfoHook());
        }
        self.maybeDestroyLazyContext();
        if (self.ctx != null) self.arbiter.refreshCardMem();

        const elapsed_ms = @max(@as(i64, 0), self.nowMs() - t0);
        const vram = self.sampleVramMib();
        log.info("daemon unloaded model '{s}' in {d} ms (VRAM={d}/{d} MiB)", .{
            old_id orelse "unknown",
            elapsed_ms,
            vram.used_mib,
            vram.total_mib,
        });
        if (self.ctx) |c| {
            if (c.setCurrent()) |_| {
                _ = cuda.memInfo() catch |err| {
                    if (self.observeCudaError("unloadModel.memInfo", err)) return error.CudaContextPoisoned;
                };
            } else |err| {
                if (self.observeCudaError("unloadModel.setCurrent", err)) return error.CudaContextPoisoned;
            }
        }
    }

    fn daemonMemInfoQuery(raw: *anyopaque) ?vram_arbiter.CardMemSample {
        const self = cast(raw);
        const c = self.ctx orelse return null;
        c.setCurrent() catch return null;
        const mem = cuda.memInfo() catch return null;
        return .{ .used_mib = mem.used() >> 20, .total_mib = mem.total >> 20 };
    }

    fn daemonMemInfoHook(self: *ModelManagerBackend) vram_arbiter.MemInfoHook {
        return .{ .ctx = self, .queryFn = daemonMemInfoQuery };
    }

    fn recordVramRefusal(self: *ModelManagerBackend, model_id: []const u8, need_mib: u64, other_mib: u64, ceiling_mib: u64) void {
        self.state_mu.lockUncancelable(self.io);
        self.last_vram_refusal = vram_arbiter.VramLoadRefusal.init(model_id, need_mib, other_mib, ceiling_mib);
        self.state_mu.unlock(self.io);
    }

    /// Estimates minimum VRAM (MiB) required to load `preset` under elastic/dense constraints (`#191`).
    fn estimatePresetMinVramMib(self: *const ModelManagerBackend, preset: *const daemon_config.ModelPreset, moe_min_mib: u64) u64 {
        if (self.test_preset_min_vram_mib > 0) return self.test_preset_min_vram_mib;
        if (self.testLoadFn != null) return 0;
        return switch (preset.arch) {
            .qwen4 => |q4| blk: {
                if (comptime !scheduler.is_multi_client) break :blk 0;
                const lay = scheduler.ContinuousScheduler.main_layout;
                var need_mib: u64 = (lay.weights_bytes + lay.registers_bytes + lay.page_table_bytes + lay.state_bytes) >> 20;
                if (q4.dflash_path != null) {
                    need_mib += 2_048;
                } else if (q4.mtp) {
                    need_mib += 512;
                }
                break :blk need_mib + moe_min_mib + 256;
            },
            .glimmer => |gl| blk: {
                var need_mib: u64 = if (gl.host_token_embd) 14_226 else 14_947;
                need_mib += if (std.mem.eql(u8, gl.kv_mode, "f16")) @as(u64, 512) else 260;
                need_mib += 350; // scratch
                if (gl.dflash_path != null) need_mib += 2_065;
                break :blk need_mib;
            },
            .nemochonk => |nc| blk: {
                const pin_mib: u64 = if (nc.g8i8_dir != null) 640 else 480;
                const base_mib: u64 = 5_100 + 400 + 450 + (if (nc.dflash_path != null) @as(u64, 2_048) else if (nc.mtp > 0) @as(u64, 500) else 0);
                break :blk base_mib + @max(pin_mib, moe_min_mib);
            },
        };
    }

    fn ensureCudaContext(self: *ModelManagerBackend) cuda.Error!cuda.Context {
        if (self.ctx) |c| return c;
        try cuda.init();
        const dev = try cuda.Device.get(0);
        const c = try cuda.Context.create(dev, .{});
        self.ctx = c;
        self.arbiter.setMemInfoHook(self.daemonMemInfoHook());
        self.arbiter.refreshCardMem();
        return c;
    }

    fn maybeDestroyLazyContext(self: *ModelManagerBackend) void {
        if (self.persistent_cuda) return;
        if (self.ctx) |*c| {
            self.arbiter.setMemInfoHook(null);
            c.destroy() catch |err| log.warn("daemon lazy ctx destroy failed: {t}", .{err});
            self.ctx = null;
        }
    }

    fn initNemoChonk(
        self: *ModelManagerBackend,
        preset: *const daemon_config.ModelPreset,
        nc: daemon_config.NemoChonkSpec,
        ctx: cuda.Context,
        live_bounds: vram_arbiter.PolicyBounds,
        load_prog: ?cuda.transfer.ByteProgressHook,
    ) nemochonk_backend.Error!ActiveLlm {
        const d = self.loaded.daemon;
        const cold_policy: nemochonk_backend.ColdPolicy = if (std.mem.eql(u8, nc.cold_policy, "silent"))
            .silent
        else if (std.mem.eql(u8, nc.cold_policy, "balanced"))
            .balanced
        else
            .max;
        const kv_mode: ?nemochonk_backend.KvMode = if (std.mem.eql(u8, nc.kv_mode, "f16"))
            .f16
        else if (std.mem.eql(u8, nc.kv_mode, "q8_0"))
            .q8_0
        else if (std.mem.eql(u8, nc.kv_mode, "sealkv_q4_1"))
            .sealkv_q4_1
        else
            null;
        const backend = try nemochonk_backend.NemoChonkBackend.init(self.gpa, self.io, .{
            .model_dir = nc.dir,
            .model_name = preset.id,
            .max_ctx = nc.ctx,
            .mtp_depth = nc.mtp,
            .prefill_chunk = nc.prefill_chunk,
            .vram_ceiling_mib = live_bounds.ceiling_mib,
            .vram_max_mib = live_bounds.hard_ceiling_mib,
            .hot_expert_budget_mib = nc.vram_budget,
            .cold_policy = cold_policy,
            .kv_mode = kv_mode,
            .cpu_threads = nc.cpu_threads,
            .auto_vram = live_bounds.auto_vram,
            .kv_disk_dir = d.kv_disk_dir,
            .kv_disk_max_bytes = d.kv_disk_max_gib * (1 << 30),
            .kv_key_ring = &self.kv_key_ring,
            .external_context = ctx,
            .external_arbiter = &self.arbiter,
            .dflash_path = nc.dflash_path,
            .g8i8_dir = nc.g8i8_dir,
            .lora_path = nc.lora_path,
            .lora_scale = nc.lora_scale,
            .lora_mode = nc.lora_mode,
            .sampling_presets = preset.sampling_presets,
            .load_progress = load_prog,
        });
        return .{ .nemochonk = backend };
    }

    fn initGlimmer(
        self: *ModelManagerBackend,
        preset: *const daemon_config.ModelPreset,
        gl: daemon_config.GlimmerSpec,
        ctx: cuda.Context,
        live_bounds: vram_arbiter.PolicyBounds,
        load_prog: ?cuda.transfer.ByteProgressHook,
    ) glimmer_backend.Error!ActiveLlm {
        const d = self.loaded.daemon;
        const kv_mode: ?glimmer.KvMode = if (std.mem.eql(u8, gl.kv_mode, "f16"))
            .f16
        else if (std.mem.eql(u8, gl.kv_mode, "sealkv_q4_1"))
            .sealkv_q4_1
        else
            null;
        const backend = try glimmer_backend.GlimmerBackend.init(self.gpa, self.io, .{
            .gguf_path = gl.model,
            .dflash_path = gl.dflash_path,
            .mmproj_path = gl.mmproj,
            .model_name = preset.id,
            .max_ctx = gl.ctx,
            .initial_kv_cap = gl.initial_kv_cap,
            .kv_mode = kv_mode,
            .host_token_embd = gl.host_token_embd,
            .max_batch_rows = if (gl.prefill_chunk > 0) gl.prefill_chunk else glimmer.config.default_prefill_chunk,
            .vram_ceiling_mib = live_bounds.ceiling_mib,
            .vram_max_mib = live_bounds.hard_ceiling_mib,
            .auto_vram = live_bounds.auto_vram,
            .external_context = ctx,
            .external_arbiter = &self.arbiter,
            .lora_path = gl.lora_path,
            .lora_scale = gl.lora_scale,
            .lora_mode = gl.lora_mode,
            .kv_disk_dir = d.kv_disk_dir,
            .kv_disk_max_bytes = d.kv_disk_max_gib * (1 << 30),
            .kv_key_ring = &self.kv_key_ring,
            .sampling_presets = preset.sampling_presets,
            .load_progress = load_prog,
        });
        return .{ .glimmer = backend };
    }

    fn initQwen4(
        self: *ModelManagerBackend,
        preset: *const daemon_config.ModelPreset,
        q4: daemon_config.Qwen4Spec,
        ctx: cuda.Context,
        live_bounds: vram_arbiter.PolicyBounds,
        load_prog: ?weights.arena.ByteProgressHook,
    ) (scheduler.Error || std.Thread.SpawnError || error{UnsupportedBuild})!ActiveLlm {
        if (comptime !scheduler.is_multi_client) {
            log.err("Qwen4 daemon hot-swap requires a multi-client build (-Dprofile=voice-1m or -Dmax-slots > 1)", .{});
            return error.UnsupportedBuild;
        } else {
            const d = self.loaded.daemon;
            const slot = try self.gpa.create(Qwen4Slot);
            errdefer self.gpa.destroy(slot);

            const mmproj_opt = if (q4.no_vision) null else q4.mmproj;
            slot.ctx = ctx;
            slot.sched = try scheduler.ContinuousScheduler.init(self.gpa, self.io, .{
                .model_path = q4.model,
                .ple_path = q4.ple_path,
                .model_name = preset.id,
                .ple_mode = q4.ple,
                .enable_mtp = q4.mtp,
                .dflash_path = q4.dflash_path,
                .prefill_chunk = q4.prefill_chunk,
                .initial_moe_vram_mib = q4.vram_budget,
                .elastic_policy = d.vram_policy,
                .hybrid_cpu_moe = q4.hybrid_cpu_moe,
                .hybrid_cpu_threads = q4.hybrid_cpu_threads,
                .vram_limit = live_bounds.ceiling_mib * (1 << 20),
                .mmproj_path = mmproj_opt,
                .vision_kernel_image = if (mmproj_opt != null) self.kernels.vision else null,
                .kv_disk_dir = d.kv_disk_dir,
                .kv_disk_max_bytes = d.kv_disk_max_gib * (1 << 30),
                .kv_key_ring = &self.kv_key_ring,
                .external_context = ctx,
                .external_arbiter = &self.arbiter,
                .lora_path = q4.lora_path,
                .lora_scale = q4.lora_scale,
                .lora_mode = q4.lora_mode,
                .load_progress = load_prog,
            }, self.kernels.main, self.kernels.mtp, self.kernels.prefill);
            errdefer slot.sched.deinit();
            // Drop load-only GGUF shards (~21 GiB) from Linux page cache now that weights live in VRAM + host_mirror (`#205`).
            adviseGgufOrShardsDontNeed(q4.model);

            var hub_cfg = self.http_config;
            hub_cfg.vram_high_water_mib = live_bounds.ceiling_mib;
            hub_cfg.max_vram_ceiling_mib = live_bounds.hard_ceiling_mib;
            hub_cfg.auto_vram = live_bounds.auto_vram;
            hub_cfg.default_reasoning_effort = preset.reasoning_effort;
            hub_cfg.sampling_presets = preset.sampling_presets;
            slot.hub = hub_mod.MultiClientHub.init(self.gpa, self.io, &slot.sched, hub_cfg);
            errdefer slot.hub.deinit();

            slot.adapter = llm_backend.MultiClientAdapter.init(&slot.hub);
            slot.loop_thread = try std.Thread.spawn(.{}, Qwen4Slot.loopMain, .{slot});
            return .{ .qwen4 = slot };
        }
    }

    fn sampleVramMib(self: *const ModelManagerBackend) struct { used_mib: u64, total_mib: u64 } {
        const c = self.ctx orelse return .{ .used_mib = 0, .total_mib = 0 };
        c.setCurrent() catch return .{ .used_mib = 0, .total_mib = 0 };
        const mem = cuda.memInfo() catch return .{ .used_mib = 0, .total_mib = 0 };
        return .{
            .used_mib = (mem.total - mem.free) >> 20,
            .total_mib = mem.total >> 20,
        };
    }

    /// Installs a custom in-memory `LlmBackend` for host unit tests without GPU weights (`#175`).
    pub fn setCustomActiveForTest(self: *ModelManagerBackend, backend: LlmBackend) void {
        self.state_mu.lockUncancelable(self.io);
        defer self.state_mu.unlock(self.io);
        self.active = .{ .custom = backend };
        self.active_id = backend.modelName();
    }

    /// Acquires a short snapshot of the active backend (caller must hold `in_flight` lease
    /// or `lifecycle_mu` for blocking operations).
    fn activeBackend(self: *ModelManagerBackend) ?LlmBackend {
        self.state_mu.lockUncancelable(self.io);
        defer self.state_mu.unlock(self.io);
        return self.active.asBackend();
    }

    // -------------------------------------------------------------------------
    // LlmBackend VTable implementation
    // -------------------------------------------------------------------------

    fn modelInfoImpl(ptr: *anyopaque) llm_backend.ModelInfo {
        const self = cast(ptr);
        self.state_mu.lockUncancelable(self.io);
        const b = self.active.asBackend();
        const preset = self.active_preset;
        self.state_mu.unlock(self.io);
        if (b) |active| {
            var info = active.modelInfo();
            if (preset) |p| {
                info.default_reasoning_effort = p.reasoning_effort;
                info.sampling_presets = p.sampling_presets;
            }
            return info;
        }
        return .{
            .model_name = "none",
            .max_ctx = 0,
            .mtp_depth = 0,
            .prefill_chunk = 0,
        };
    }

    fn capabilitiesImpl(ptr: *anyopaque) llm_backend.Capabilities {
        const self = cast(ptr);
        self.state_mu.lockUncancelable(self.io);
        const b = self.active.asBackend();
        self.state_mu.unlock(self.io);
        if (b) |active| {
            var caps = active.capabilities();
            const can_vqa = active.hasVision() and caps.vqa_score and (active.hasScoreVisionHook() or active.qwen4Tokenizer() != null);
            caps.vqa_score = can_vqa;
            caps.vqa_score_batch = can_vqa and caps.vqa_score_batch;
            return caps;
        }
        return .{
            .vram_arbiter = true,
            .cache_control = true,
            .concurrent_http = true,
            .max_slots = 1,
        };
    }

    fn hasHookImpl(ptr: *anyopaque, hook: llm_backend.OptionalHook) bool {
        const b = cast(ptr).activeBackend() orelse return false;
        return switch (hook) {
            .prefill_multimodal => b.hasMultimodalPrefill(),
            .score_vision => b.hasScoreVisionHook(),
            .score_vision_batch => b.hasScoreVisionBatchHook(),
            .step_speculative => b.vtable.stepSpeculative != null,
            .snapshot_prefix => b.vtable.snapshotPrefix != null,
            .restore_prefix => b.vtable.restorePrefix != null,
        };
    }

    fn telemetryImpl(ptr: *anyopaque) hub_mod.TelemetrySnapshot {
        const self = cast(ptr);
        // Never trigger autoload and never block on slow loads; if a load/unload is in
        // progress, return live arbiter + CUDA telemetry directly.
        if (self.lifecycle_mu.tryLock()) {
            defer self.lifecycle_mu.unlock(self.io);
            if (self.active.asBackend()) |active| return active.telemetry();
        }
        const vram = self.sampleVramMib();
        const bounds = self.arbiter.livePolicyBounds();
        return .{
            .max_ctx = 0,
            .prefill_rows = 0,
            .vram_used_mib = vram.used_mib,
            .vram_total_mib = vram.total_mib,
            .active_slots = 0,
            .max_slots = 0,
            .queued_requests = 0,
            .auto_vram = bounds.auto_vram,
            .vram_ceiling_mib = bounds.ceiling_mib,
            .aux = self.arbiter.snapshot(),
        };
    }

    fn lastVramLoadRefusalImpl(ptr: *anyopaque) ?vram_arbiter.VramLoadRefusal {
        const self = cast(ptr);
        self.state_mu.lockUncancelable(self.io);
        defer self.state_mu.unlock(self.io);
        return self.last_vram_refusal;
    }

    fn vramBreakdownImpl(ptr: *anyopaque) ?metrics.VramBreakdown {
        const self = cast(ptr);
        if (self.lifecycle_mu.tryLock()) {
            defer self.lifecycle_mu.unlock(self.io);
            if (self.active.asBackend()) |active| return active.vramBreakdown();
        }
        return null;
    }

    fn chatFormatImpl(ptr: *anyopaque, ra: Allocator, req: llm_backend.ChatFormatRequest) llm_backend.EncodeError![]u32 {
        const b = cast(ptr).activeBackend() orelse return error.TokenizeFailed;
        return b.chatFormat(ra, req);
    }

    fn encodeTextImpl(ptr: *anyopaque, ra: Allocator, text: []const u8, add_special: bool) llm_backend.EncodeError![]u32 {
        const b = cast(ptr).activeBackend() orelse return error.TokenizeFailed;
        return b.encodeText(ra, text, add_special);
    }

    fn prefillDeltaImpl(ptr: *anyopaque, req: llm_backend.GenerateRequest, sink: ?llm_backend.StreamSink) common.Error!common.GenerateStats {
        const self = cast(ptr);
        const b = self.activeBackend() orelse return error.CallbackFailed;
        return b.prefillDelta(req, sink) catch |err| {
            _ = self.observeCudaError("prefillDelta", err);
            return err;
        };
    }

    fn prefillMultimodalImpl(ptr: *anyopaque, req: llm_backend.GenerateRequest, sink: ?llm_backend.StreamSink) common.Error!common.GenerateStats {
        const self = cast(ptr);
        const b = self.activeBackend() orelse return error.CallbackFailed;
        return b.prefillMultimodal(req, sink) catch |err| {
            _ = self.observeCudaError("prefillMultimodal", err);
            return err;
        };
    }

    fn arbiterImpl(ptr: *anyopaque) ?*vram_arbiter.VramArbiter {
        return &cast(ptr).arbiter;
    }

    fn vramStatusImpl(ptr: *anyopaque) ?vram_arbiter.StatusSnapshot {
        const self = cast(ptr);
        if (self.lifecycle_mu.tryLock()) {
            defer self.lifecycle_mu.unlock(self.io);
            if (self.active.asBackend()) |active| return active.vramStatus();
        }
        return self.arbiter.statusSnapshot();
    }

    fn elasticStatusImpl(ptr: *anyopaque) ?llm_backend.ElasticStatus {
        const self = cast(ptr);
        if (self.lifecycle_mu.tryLock()) {
            defer self.lifecycle_mu.unlock(self.io);
            if (self.active.asBackend()) |active| return active.elasticStatus();
        }
        return null;
    }

    fn resizeElasticImpl(ptr: *anyopaque, req: llm_backend.ElasticResizeRequest) llm_backend.ElasticResizeError!llm_backend.ElasticResizeResult {
        const self = cast(ptr);
        self.lifecycle_mu.lockUncancelable(self.io);
        defer self.lifecycle_mu.unlock(self.io);
        const active = self.active.asBackend() orelse return error.ElasticVramNotEnabled;
        return active.resizeElastic(req);
    }

    fn applyVramPolicyImpl(ptr: *anyopaque, upd: llm_backend.VramPolicyUpdate) ?vram_arbiter.StatusSnapshot {
        const self = cast(ptr);
        self.lifecycle_mu.lockUncancelable(self.io);
        defer self.lifecycle_mu.unlock(self.io);
        if (self.active.asBackend()) |active| return active.applyVramPolicy(upd);
        return llm_backend.applyPolicyToArbiter(&self.arbiter, self.io, upd);
    }

    fn applyVramWorkflowsImpl(ptr: *anyopaque, upd: llm_backend.VramWorkflowsUpdate) ?vram_arbiter.StatusSnapshot {
        const self = cast(ptr);
        self.lifecycle_mu.lockUncancelable(self.io);
        defer self.lifecycle_mu.unlock(self.io);
        if (self.active.asBackend()) |active| return active.applyVramWorkflows(upd);
        return llm_backend.applyWorkflowsToArbiter(&self.arbiter, upd);
    }

    fn wantsWatchdogImpl(_: *anyopaque, _: bool) bool {
        // Always run the watchdog in daemon mode so idle_unload_s and auxiliary TTL evictions fire.
        return true;
    }

    fn tickAutoVramImpl(ptr: *anyopaque, now_ms: i64) void {
        const self = cast(ptr);
        const idle_s = self.loaded.daemon.idle_unload_s;
        // Always compare `last_activity_ms` against the same `.awake` monotonic clock (`self.nowMs()`).
        const mono_now_ms = self.nowMs();

        // 1. Enforce idle_unload_s when no requests are in flight.
        self.state_mu.lockUncancelable(self.io);
        const expired = shouldIdleUnload(self.active != .unloaded, self.in_flight, self.last_activity_ms, mono_now_ms, idle_s);
        self.state_mu.unlock(self.io);
        if (expired) {
            if (self.lifecycle_mu.tryLock()) {
                defer self.lifecycle_mu.unlock(self.io);
                self.state_mu.lockUncancelable(self.io);
                const still_expired = shouldIdleUnload(self.active != .unloaded, self.in_flight, self.last_activity_ms, mono_now_ms, idle_s);
                self.state_mu.unlock(self.io);
                if (still_expired) {
                    log.info("idle_unload_s ({d}s) reached; auto-unloading active LLM to 0 MiB", .{idle_s});
                    self.unloadModelLockedLifecycle(null, false, null) catch |err| {
                        log.debug("idle auto-unload skipped: {t}", .{err});
                    };
                }
            }
            return;
        }

        // 2. Forward auto-VRAM & auxiliary TTL evictions without blocking lifecycle transitions.
        if (self.lifecycle_mu.tryLock()) {
            defer self.lifecycle_mu.unlock(self.io);
            if (self.active.asBackend()) |active| {
                active.tickAutoVram(now_ms);
            } else {
                _ = self.arbiter.tickEvictions(now_ms);
            }
        }
    }

    fn metricsStoreImpl(ptr: *anyopaque) ?*metrics.MetricsStore {
        return &cast(ptr).metrics_store;
    }

    fn runControlImpl(ptr: *anyopaque, op: hub_mod.ControlOp) hub_mod.ControlResult {
        const self = cast(ptr);
        self.lifecycle_mu.lockUncancelable(self.io);
        defer self.lifecycle_mu.unlock(self.io);
        if (self.active.asBackend()) |active| {
            return active.runControl(op) orelse .{ .err = error.CallbackFailed };
        }
        return switch (op) {
            .get_cache_stats => .{ .cache_stats = .{
                .radix = .{},
                .disk = .{
                    .keys_loaded = self.kv_key_ring.count(),
                    .require_key = self.kv_key_ring.require_key,
                },
            } },
            .unlock_cache_key => .{ .cache_key_unlocked = 0 },
            .lock_cache_key => .{ .cache_key_locked = 0 },
            else => .{ .err = error.CallbackFailed },
        };
    }

    fn cancelActiveImpl(ptr: *anyopaque) bool {
        const self = cast(ptr);
        self.state_mu.lockUncancelable(self.io);
        const b = self.active.asBackend();
        self.state_mu.unlock(self.io);
        return if (b) |active| active.cancelActive() else false;
    }

    fn qwen4TokenizerImpl(ptr: *anyopaque) ?*const tokenizer.Tokenizer {
        const b = cast(ptr).activeBackend() orelse return null;
        return b.qwen4Tokenizer();
    }

    fn scoreVisionImpl(
        ptr: *anyopaque,
        ra: Allocator,
        image: *const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []llm_backend.VisionClauseScore,
    ) common.Error!void {
        const self = cast(ptr);
        const b = self.activeBackend() orelse return error.CallbackFailed;
        return b.scoreVision(ra, image, clauses, out_scores) catch |err| {
            _ = self.observeCudaError("scoreVision", err);
            return err;
        };
    }

    fn scoreVisionBatchImpl(
        ptr: *anyopaque,
        ra: Allocator,
        images: []const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []llm_backend.VisionClauseScore,
    ) common.Error!void {
        const self = cast(ptr);
        const b = self.activeBackend() orelse return error.CallbackFailed;
        return b.scoreVisionBatch(ra, images, clauses, out_scores) catch |err| {
            _ = self.observeCudaError("scoreVisionBatch", err);
            return err;
        };
    }

    fn listModelsJsonImpl(ptr: *anyopaque, gpa: Allocator) Allocator.Error![]u8 {
        const self = cast(ptr);
        self.state_mu.lockUncancelable(self.io);
        const cur_active = self.active_id;
        const cur_loading = self.loading_id;
        const cur_backend = self.active.asBackend();
        self.state_mu.unlock(self.io);

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);

        try out.appendSlice(gpa, "{\"object\":\"list\",\"data\":[");
        for (self.loaded.models, 0..) |*m, idx| {
            if (idx > 0) try out.append(gpa, ',');
            const is_loaded = cur_active != null and std.mem.eql(u8, cur_active.?, m.id);
            const is_loading = cur_loading != null and std.mem.eql(u8, cur_loading.?, m.id);
            const status_str: []const u8 = if (is_loaded) "loaded" else if (is_loading) "loading" else "unloaded";
            const max_len: u32 = switch (m.arch) {
                .nemochonk => |nc| nc.ctx,
                .qwen4 => scheduler.ContinuousScheduler.max_ctx,
                .glimmer => |gl| gl.ctx,
            };
            const has_vis: bool = if (is_loaded and cur_backend != null)
                cur_backend.?.hasVision()
            else switch (m.arch) {
                .nemochonk => true,
                .qwen4 => |q4| !q4.no_vision and q4.mmproj != null,
                .glimmer => |gl| gl.mmproj != null,
            };
            const input_json = if (has_vis) "[\"text\",\"image\"]" else "[\"text\"]";

            try out.appendSlice(gpa, "{\"id\":");
            try openai.appendJsonString(gpa, &out, m.id);
            try out.print(
                gpa,
                ",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"neutrino\"," ++
                    "\"source\":\"preset\",\"architecture\":\"{s}\",\"max_model_len\":{d}," ++
                    "\"input\":{s},\"capabilities\":{{\"vision\":{}}},\"status\":{{\"value\":\"{s}\"}}",
                .{ m.arch.name(), max_len, input_json, has_vis, status_str },
            );
            if (is_loaded and cur_backend != null) {
                const snap = cur_backend.?.telemetry();
                try out.print(gpa, ",\"vram_mib\":{d}", .{snap.vram_used_mib});
            }
            if (m.description) |desc| {
                try out.appendSlice(gpa, ",\"description\":");
                try openai.appendJsonString(gpa, &out, desc);
            }
            const loaded_b: ?llm_backend.LlmBackend = if (is_loaded) cur_backend else null;
            try out.append(gpa, ',');
            try model_defaults.appendDefaultsFieldJson(gpa, &out, model_defaults.fromDaemonPreset(m, loaded_b));
            try out.append(gpa, '}');
        }
        try out.appendSlice(gpa, "]}\n");
        return out.toOwnedSlice(gpa);
    }

    fn loadModelImpl(ptr: *anyopaque, id: []const u8) ModelOpError!void {
        return cast(ptr).loadModel(id);
    }

    fn unloadModelImpl(ptr: *anyopaque, id: ?[]const u8, force: bool) ModelOpError!void {
        return cast(ptr).unloadModel(id, force);
    }

    fn checkModelTargetImpl(ptr: *anyopaque, requested_model: ?[]const u8) ModelOpError!llm_backend.ModelTargetCheck {
        const self = cast(ptr);
        if (self.isCudaPoisoned()) return error.CudaContextPoisoned;
        const req_id: ?[]const u8 = if (requested_model) |rm| (if (rm.len > 0) rm else null) else null;
        const want_preset: ?*const daemon_config.ModelPreset = if (req_id) |rid|
            self.loaded.findModel(rid) orelse return error.UnknownModel
        else
            null;

        self.state_mu.lockUncancelable(self.io);
        const cur_active = self.active != .unloaded;
        const cur_id = self.active_id;
        self.state_mu.unlock(self.io);

        if (cur_active and cur_id != null) {
            if (want_preset == null or std.mem.eql(u8, cur_id.?, want_preset.?.id)) {
                return .{ .ready = cur_id.? };
            }
        }
        if (!self.loaded.daemon.autoload_on_request) return error.NoModelLoaded;
        const target_preset: *const daemon_config.ModelPreset = want_preset orelse blk: {
            const def_id = self.loaded.daemon.default_model orelse return error.NoModelLoaded;
            break :blk self.loaded.findModel(def_id) orelse return error.UnknownModel;
        };
        return .{ .needs_load = target_preset.id };
    }

    fn ensureModelLoadedImpl(ptr: *anyopaque, requested_model: ?[]const u8) ModelOpError!void {
        return ensureModelLoadedWithProgressImpl(ptr, requested_model, null);
    }

    fn ensureModelLoadedWithProgressImpl(
        ptr: *anyopaque,
        requested_model: ?[]const u8,
        prog: ?*progress.RequestProgress,
    ) ModelOpError!void {
        const self = cast(ptr);
        if (self.isCudaPoisoned()) return error.CudaContextPoisoned;
        const req_id: ?[]const u8 = if (requested_model) |rm|
            if (rm.len > 0) rm else null
        else
            null;

        // Validate explicit model ID against the daemon catalog first.
        const want_preset: ?*const daemon_config.ModelPreset = if (req_id) |rid|
            self.loaded.findModel(rid) orelse return error.UnknownModel
        else
            null;

        // Fast path: requested model (or any active model when omitted) is already loaded.
        self.state_mu.lockUncancelable(self.io);
        if (self.active != .unloaded and self.active_id != null) {
            if (want_preset == null or std.mem.eql(u8, self.active_id.?, want_preset.?.id)) {
                self.in_flight += 1;
                self.last_activity_ms = self.nowMs();
                self.state_mu.unlock(self.io);
                return;
            }
        }
        self.state_mu.unlock(self.io);

        // Slow path: resolve autoload / hot-swap target.
        if (!self.loaded.daemon.autoload_on_request) {
            return error.NoModelLoaded;
        }
        const target_preset: *const daemon_config.ModelPreset = want_preset orelse blk: {
            const def_id = self.loaded.daemon.default_model orelse return error.NoModelLoaded;
            break :blk self.loaded.findModel(def_id) orelse return error.UnknownModel;
        };

        // If another request is already loading the same model, mirror its byte progress while waiting.
        while (!self.lifecycle_mu.tryLock()) {
            if (prog) |p| {
                const done = self.load_done_bytes.load(.acquire);
                const total = self.load_total_bytes.load(.acquire);
                if (total > 0) p.loadBytes(done, total);
            }
            self.io.sleep(.fromMilliseconds(100), .awake) catch |err| log.debug("load wait sleep interrupted: {t}", .{err});
        }
        defer self.lifecycle_mu.unlock(self.io);

        try self.loadModelLockedLifecycleWithProgress(target_preset, prog);

        self.state_mu.lockUncancelable(self.io);
        if (self.active == .unloaded) {
            self.state_mu.unlock(self.io);
            return error.LoadFailed;
        }
        self.in_flight += 1;
        self.last_activity_ms = self.nowMs();
        self.state_mu.unlock(self.io);
    }

    fn releaseModelImpl(ptr: *anyopaque) void {
        const self = cast(ptr);
        self.state_mu.lockUncancelable(self.io);
        if (self.in_flight > 0) self.in_flight -= 1;
        self.last_activity_ms = self.nowMs();
        if (self.in_flight == 0) self.idle_cond.broadcast(self.io);
        self.state_mu.unlock(self.io);
    }
};

fn adviseGgufOrShardsDontNeed(path: []const u8) void {
    weights.mmap.adviseFileDontNeed(path);
    const split = common.parseSplitSuffix(path) orelse return;
    var buf: [4096]u8 = undefined;
    var shard_idx: u32 = 1;
    while (shard_idx <= split.total) : (shard_idx += 1) {
        if (shard_idx == split.index) continue;
        const cand = std.mem.print(&buf, "{s}-{d:0>5}-of-{d:0>5}.gguf", .{
            split.prefix,
            shard_idx,
            split.total,
        }) catch continue;
        weights.mmap.adviseFileDontNeed(cand);
    }
}

fn adviseDirSuffixDontNeed(gpa: Allocator, io: std.Io, dir_path: []const u8, suffix: []const u8) void {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |ent| {
        if (ent.kind != .file and ent.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, ent.name, suffix)) continue;
        const full = std.Io.Dir.path.join(gpa, &.{ dir_path, ent.name }) catch continue;
        defer gpa.free(full);
        weights.mmap.adviseFileDontNeed(full);
    }
}

fn incomingPinnedMib(preset: ?*const daemon_config.ModelPreset) u64 {
    const p = preset orelse return 0;
    return switch (p.arch) {
        .qwen4 => 16_640,
        .nemochonk => 6_144,
        .glimmer => 1_024,
    };
}

/// Decides whether NemoChonk `*.g8i8.bin` page cache must be dropped on unload or swap (`#205`).
pub fn shouldDropG8i8PageCache(
    mem: weights.mmap.MemInfo,
    incoming_pinned_mib: u64,
    ram_min_free_mib: u64,
    is_swap: bool,
) bool {
    const total_mib = mem.totalMib();
    if (total_mib == 0) return true;
    const avail_mib = mem.availableMib();
    if (!is_swap) return avail_mib < ram_min_free_mib;
    const non_cache_mib = total_mib -| avail_mib;
    return non_cache_mib +| incoming_pinned_mib +| 22_970 +| 2_048 > total_mib;
}

/// RAM-aware Linux page-cache reclamation for weight files belonging to `preset` after unload (`#205`).
pub fn adviseDontNeedPreset(
    gpa: Allocator,
    io: std.Io,
    preset: *const daemon_config.ModelPreset,
    incoming_preset: ?*const daemon_config.ModelPreset,
    ram_min_free_mib: u64,
) void {
    if (comptime builtin.os.tag != .linux) return;
    const mem = weights.mmap.readProcMeminfo(io);
    const total_mib = mem.totalMib();
    const avail_mib = mem.availableMib();
    const non_cache_mib = total_mib -| avail_mib;
    const incoming_mib = incomingPinnedMib(incoming_preset);
    switch (preset.arch) {
        .nemochonk => |nc| {
            if (nc.g8i8_dir) |gd| {
                const is_swap = incoming_preset != null;
                const drop_g8i8 = shouldDropG8i8PageCache(mem, incoming_mib, ram_min_free_mib, is_swap);
                if (!is_swap) {
                    if (!drop_g8i8) {
                        log.info("keeping NemoChonk g8i8 + tok_embeddings page cache warm on unload (avail={d} MiB >= min_free={d} MiB)", .{
                            avail_mib,
                            ram_min_free_mib,
                        });
                        return;
                    }
                    log.info("dropping NemoChonk g8i8 + safetensors page cache on unload (avail={d} MiB < min_free={d} MiB)", .{
                        avail_mib,
                        ram_min_free_mib,
                    });
                    adviseDirSuffixDontNeed(gpa, io, nc.dir, ".safetensors");
                    adviseDirSuffixDontNeed(gpa, io, gd, ".g8i8.bin");
                    return;
                }
                // Swap: always drop dense safetensors shards (7.8-9.3 GiB), keep g8i8 unless RAM is tight.
                adviseDirSuffixDontNeed(gpa, io, nc.dir, ".safetensors");
                if (drop_g8i8) {
                    log.info("dropping NemoChonk g8i8 page cache on swap to '{s}' (non_cache={d} + incoming={d} + 25018 > total={d} MiB)", .{
                        incoming_preset.?.id,
                        non_cache_mib,
                        incoming_mib,
                        total_mib,
                    });
                    adviseDirSuffixDontNeed(gpa, io, gd, ".g8i8.bin");
                } else {
                    log.info("keeping NemoChonk g8i8 page cache warm across swap to '{s}' (non_cache={d} + incoming={d} + 27596 <= total={d} MiB)", .{
                        incoming_preset.?.id,
                        non_cache_mib,
                        incoming_mib,
                        total_mib,
                    });
                }
            } else {
                adviseDirSuffixDontNeed(gpa, io, nc.dir, ".safetensors");
            }
        },
        .qwen4 => |q4| {
            adviseGgufOrShardsDontNeed(q4.model);
            if (q4.ple_path) |pp| weights.mmap.adviseFileDontNeed(pp);
            if (q4.mmproj) |mp| weights.mmap.adviseFileDontNeed(mp);
        },
        .glimmer => |gl| {
            adviseGgufOrShardsDontNeed(gl.model);
            if (gl.dflash_path) |dp| weights.mmap.adviseFileDontNeed(dp);
            if (gl.mmproj) |mp| weights.mmap.adviseFileDontNeed(mp);
        },
    }
}

test "shouldDropG8i8PageCache keeps g8i8 warm on plentiful RAM and drops under pressure (#205)" {
    const plenty: weights.mmap.MemInfo = .{
        .total_kib = 64_000 << 10,
        .available_kib = 50_000 << 10,
        .free_kib = 10_000 << 10,
        .cached_kib = 38_000 << 10,
    };
    try std.testing.expect(!shouldDropG8i8PageCache(plenty, 0, 12_288, false));
    try std.testing.expect(!shouldDropG8i8PageCache(plenty, 16_640, 12_288, true));

    const tight_swap: weights.mmap.MemInfo = .{
        .total_kib = 64_000 << 10,
        .available_kib = 39_000 << 10,
        .free_kib = 4_000 << 10,
        .cached_kib = 33_000 << 10,
    };
    // non_cache=25000 + qwen4(16640) + 25018 = 66658 > 64000 -> drop on Qwen4 swap, keep on Glimmer swap!
    try std.testing.expect(shouldDropG8i8PageCache(tight_swap, 16_640, 12_288, true));
    try std.testing.expect(!shouldDropG8i8PageCache(tight_swap, 1_024, 12_288, true));

    const low_avail: weights.mmap.MemInfo = .{
        .total_kib = 64_000 << 10,
        .available_kib = 8_000 << 10,
    };
    try std.testing.expect(shouldDropG8i8PageCache(low_avail, 0, 12_288, false));
    try std.testing.expect(shouldDropG8i8PageCache(.{}, 0, 12_288, false));
}
