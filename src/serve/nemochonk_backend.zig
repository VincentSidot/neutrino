//! `LlmBackend` serving adapter for `NemoChonk-Nano-95B-A7B`
//! (`src/nemochonk/serve_adapter.zig` + Tekken v15 chat/reasoning/tool calling +
//! `VramArbiter`, `#121`, `#126`).
//!
//! All HTTP/SSE framing, OpenAI JSON parsing, metrics recording, and `/v1/vram/*`
//! control endpoints are handled by the shared `http.zig` + `chat_http.zig` +
//! `control_http.zig` layer via `NemoChonkBackend.asLlmBackend()`.

const std = @import("std");
const log = std.log.scoped(.nemochonk_http);
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const nemochonk = @import("nemochonk");
const common = @import("common.zig");
const sampler_mod = @import("sampler.zig");
const tool_call = @import("tool_call.zig");
const tool_mask_mod = @import("tool_mask.zig");
const scheduler = @import("scheduler.zig");
const vision_http = @import("vision_http.zig");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");
const disk_cache = @import("disk_cache.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const llm_backend = @import("llm_backend.zig");

const Allocator = std.mem.Allocator;
const TekkenTokenizer = tokenizer.tekken.TekkenTokenizer;
const ServeAdapter = nemochonk.serve_adapter.ServeAdapter;
const VramBreakdown = nemochonk.serve_adapter.VramBreakdown;

/// Default OpenAI model ID advertised by `/v1/models` and chat responses.
pub const default_model_id = "nemochonk-nano-95b-a7b";
/// Re-exported NemoChonk cold-expert execution policy (`.silent`, `.balanced`, `.max`).
pub const ColdPolicy = nemochonk.ColdPolicy;
/// Re-exported NemoChonk MQA KV cache storage mode (`.f16`, `.q8_0`, `.sealkv_q4_1`).
pub const KvMode = nemochonk.KvMode;

/// Errors returned while initializing or operating `NemoChonkBackend`.
pub const Error = error{
    OutOfMemory,
} || cuda.Error || tokenizer.tekken.Error || nemochonk.engine.Error;

/// Configuration options for `NemoChonkBackend.init`.
pub const InitOptions = struct {
    /// Directory containing NemoChonk safetensors shards, `params.json`, and `tekken.json`.
    model_dir: []const u8,
    /// Optional advertised model name override (defaults to `default_model_id`).
    model_name: ?[]const u8 = null,
    /// Context ceiling in tokens (`512..1_048_576`, auto `kv_q8` above `65_536`).
    max_ctx: u32 = 32_768,
    /// Native speculative MTP depth (`0` = off, `1..3` = MTP-1..3; default `2`).
    mtp_depth: u32 = 2,
    /// Batched prefill chunk cap (`0` = default `512`).
    prefill_chunk: u32 = 0,
    /// Card-wide VRAM ceiling in MiB (`<= 22_000` recommended for Hyprland desktop safety).
    vram_ceiling_mib: u64 = 22_000,
    /// Hard VRAM ceiling in MiB writable via `/v1/vram/policy`.
    vram_max_mib: u64 = 22 * 1024,
    /// Optional hot-expert slab VRAM budget in MiB (`0` = auto up to `13_500 MiB` under ceiling).
    hot_expert_budget_mib: u64 = 0,
    /// Number of AVX2 CPU cold-expert threads (`0` = auto).
    cpu_threads: usize = 0,
    /// CPU/GPU cold-expert execution budget (`.silent`, `.balanced`, `.max`).
    cold_policy: nemochonk.ColdPolicy = .max,
    /// Explicit MQA KV cache format (`null` = auto: F16 <= 64k, SealKV-Q4_1 > 64k).
    kv_mode: ?nemochonk.KvMode = null,
    /// Enable sovereign periodic `VramArbiter` auto-governance.
    auto_vram: bool = false,
    /// Optional L3 NVMe KV/GDP cold store directory (`--kv-disk-dir`, `#132`).
    kv_disk_dir: ?[]const u8 = null,
    /// Maximum disk footprint in bytes for `kv_disk_dir` (`--kv-disk-max-gib`).
    kv_disk_max_bytes: u64 = 24 * (1 << 30),
};

/// Live serving backend wrapping `NemoChonkEngine` (`ServeAdapter`), `TekkenTokenizer`,
/// and `VramArbiter` for `neutrino-serve --nemochonk-dir <path>`.
pub const NemoChonkBackend = struct {
    gpa: Allocator,
    io: std.Io,
    context: cuda.Context,
    tok: TekkenTokenizer,
    adapter: ServeAdapter,
    arbiter: vram_arbiter.VramArbiter,
    model_dir: []u8,
    model_name: []u8,
    has_vision: bool = false,
    pixtral_enc: ?vision.PixtralEncoder = null,
    vram_ceiling_mib: u64,
    auto_vram: bool,
    engine_mu: std.Io.Mutex = .init,
    stats_mu: std.Io.Mutex = .init,
    cached_breakdown: VramBreakdown = .{},
    cached_kv_used: u64 = 0,
    cached_vram_used_mib: u64 = 0,
    cached_vram_total_mib: u64 = 0,
    last_decode_tps: f64 = 0.0,
    last_prefill_tps: f64 = 0.0,
    active_requests: std.atomic.Value(u32) = .init(0),
    queued_requests: std.atomic.Value(u32) = .init(0),
    cancel_requested: std.atomic.Value(bool) = .init(false),

    const vtable: llm_backend.LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .vramBreakdown = vramBreakdownImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillDeltaImpl,
        // `#128` Pixtral Vision plugs directly into `.prefillMultimodal` without touching HTTP/OpenAI parsing.
        .prefillMultimodal = prefillMultimodalImpl,
        .arbiter = arbiterImpl,
        .vramStatus = vramStatusImpl,
        .elasticStatus = elasticStatusImpl,
        .resizeElastic = resizeElasticImpl,
        .applyVramPolicy = applyVramPolicyImpl,
        .applyVramWorkflows = applyVramWorkflowsImpl,
        .wantsAutoVramWatchdog = wantsWatchdogImpl,
        .tickAutoVram = tickAutoVramImpl,
        .runControl = runControlImpl,
        .cancelActive = cancelActiveImpl,
        .scoreVision = scoreVisionImpl,
    };

    /// Initializes CUDA context, loads Tekken v15 tokenizer & NemoChonk engine,
    /// and wires `VramArbiter` hooks for auxiliary engines.
    pub fn init(gpa: Allocator, io: std.Io, opts: InitOptions) Error!*NemoChonkBackend {
        try cuda.init();
        const dev = try cuda.Device.get(0);
        var ctx = try cuda.Context.create(dev, .{});
        errdefer ctx.destroy() catch |err| log.warn("nemochonk ctx destroy failed: {t}", .{err});

        const tok_path = try std.Io.Dir.path.join(gpa, &.{ opts.model_dir, "tekken.json" });
        defer gpa.free(tok_path);

        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        var tok = try TekkenTokenizer.loadFile(gpa, io, tok_path);
        errdefer tok.deinit();

        const hot_budget: u32 = if (opts.hot_expert_budget_mib > 0)
            @intCast(@min(opts.hot_expert_budget_mib, std.math.maxInt(u32)))
        else
            15_500;

        var adapter = try ServeAdapter.init(gpa, io, opts.model_dir, .{
            .vram_ceiling_bytes = opts.vram_ceiling_mib * (1 << 20),
            .max_ctx = opts.max_ctx,
            .kv_mode = opts.kv_mode, // null = auto: F16 <= 64k, SealKV-Q4_1 > 64k (1M all-in-VRAM!)
            .hot_expert_budget_mib = hot_budget,
            .cold_policy = opts.cold_policy,
            .cpu_threads = opts.cpu_threads,
            .enable_promotion = true,
            .max_promote_per_token = 280,
        }, opts.mtp_depth, opts.prefill_chunk);
        errdefer adapter.deinit();
        if (opts.kv_disk_dir) |kd| adapter.attachDiskCache(kd, opts.kv_disk_max_bytes) catch |err| {
            log.warn("NemoChonk L3 NVMe disk cache disabled ({s}): {t}", .{ kd, err });
        };

        const dir_owned = try gpa.dupe(u8, opts.model_dir);
        errdefer gpa.free(dir_owned);

        const name_owned = try gpa.dupe(u8, opts.model_name orelse default_model_id);
        errdefer gpa.free(name_owned);

        const has_vision = vision.PixtralEncoder.hasPixtralWeights(gpa, io, opts.model_dir);

        const self = try gpa.create(NemoChonkBackend);
        errdefer gpa.destroy(self);

        var arbiter = vram_arbiter.VramArbiter.init(io, opts.vram_ceiling_mib);
        arbiter.configureAutoVram(opts.auto_vram, opts.vram_ceiling_mib, opts.vram_max_mib, 512, 2_000);
        if (has_vision) {
            arbiter.register(.vision, .{
                .initial_state = .cold,
                .mode = .ephemeral,
                .pinned_bytes = 0,
                .typical_vram_bytes = 256 << 20,
                .idle_ttl_ms = 0,
            });
        }

        self.* = .{
            .gpa = gpa,
            .io = io,
            .context = ctx,
            .tok = tok,
            .adapter = adapter,
            .arbiter = arbiter,
            .model_dir = dir_owned,
            .model_name = name_owned,
            .has_vision = has_vision,
            .vram_ceiling_mib = opts.vram_ceiling_mib,
            .auto_vram = opts.auto_vram,
        };
        self.refreshCachedStatsLocked();
        self.attachArbiterHooks();

        const t1 = std.Io.Clock.awake.now(io).nanoseconds;
        const vb = self.cached_breakdown;
        log.info(
            "NemoChonk ready in {d:.2}s | model={s} ctx={d} mtp={d} vision={} | VRAM={d}/{d} MiB (dense={d} kv_dsa={d} hot_slabs={d} cold_mmap={d} MiB)",
            .{
                @as(f64, @floatFromInt(t1 - t0)) / 1e9,
                self.model_name,
                opts.max_ctx,
                self.adapter.mtp_depth,
                self.has_vision,
                self.cached_vram_used_mib,
                self.cached_vram_total_mib,
                vb.dense_mib,
                vb.kv_dsa_mib,
                vb.hot_slabs_mib,
                vb.cold_mmap_mib,
            },
        );
        return self;
    }

    /// Releases GPU buffers, tokenizer, CUDA context, and backend allocation.
    pub fn deinit(self: *NemoChonkBackend) void {
        self.context.setCurrent() catch |err| log.warn("nemochonk deinit setCurrent failed: {t}", .{err});
        if (self.pixtral_enc) |*pe| pe.deinit();
        self.adapter.deinit();
        self.tok.deinit();
        self.gpa.free(self.model_name);
        self.gpa.free(self.model_dir);
        self.context.destroy() catch |err| log.warn("nemochonk ctx destroy failed: {t}", .{err});
        self.gpa.destroy(self);
    }

    /// Returns the unified polymorphic `LlmBackend` view for `serveHttp` (`#126`).
    pub fn asLlmBackend(self: *NemoChonkBackend) llm_backend.LlmBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn cast(ptr: *anyopaque) *NemoChonkBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn attachArbiterHooks(self: *NemoChonkBackend) void {
        self.arbiter.setMemInfoHook(.{
            .ctx = self,
            .queryFn = queryCardMemHook,
        });
        self.arbiter.setElasticHook(.{
            .ctx = self,
            .currentMoeMib = currentMoeMibHook,
            .setMoeMib = setMoeMibHook,
            // Logical 256 MiB auto-VRAM quantum: NemoChonk's `resizeHotSlabs` reallocates the
            // unified slab pool, so tiny 3 MiB Hyprland VRAM wiggles must not trigger pool wipes.
            .slab_bytes = 256 << 20,
            .max_moe_mib = self.adapter.maxHotSlabsMib(),
            .hitRateFn = hitRateHook,
        });
    }

    fn queryCardMemHook(ctx: *anyopaque) ?vram_arbiter.CardMemSample {
        const self = cast(ctx);
        self.context.setCurrent() catch return null;
        const mem = cuda.memInfo() catch return null;
        return .{
            .used_mib = (mem.total - mem.free) >> 20,
            .total_mib = mem.total >> 20,
        };
    }

    fn currentMoeMibHook(ctx: *anyopaque) u64 {
        const self = cast(ctx);
        self.stats_mu.lockUncancelable(self.io);
        defer self.stats_mu.unlock(self.io);
        return self.cached_breakdown.hot_slabs_mib;
    }

    fn setMoeMibHook(ctx: *anyopaque, target_mib: u64, sync: bool) void {
        const self = cast(ctx);
        if (!sync) {
            // Avoid wiping 4,000+ warm hot slabs over tiny desktop VRAM wiggles and
            // never block `arbiter.mu` on `engine_mu` during active generation (prevents
            // `/v1/metrics` stalls & `CLOSE-WAIT` worker pileups, `#134`).
            const cur_mib = currentMoeMibHook(ctx);
            if (target_mib >= cur_mib and target_mib - cur_mib < 512) return;
            if (target_mib < cur_mib and cur_mib - target_mib < 128) return;
            if (!self.engine_mu.tryLock()) return;
        } else {
            self.engine_mu.lockUncancelable(self.io);
        }
        defer self.engine_mu.unlock(self.io);
        self.context.setCurrent() catch |err| {
            log.warn("setMoeMibHook setCurrent failed: {t}", .{err});
            return;
        };
        self.adapter.resizeHotSlabs(target_mib) catch |err| {
            log.warn("NemoChonk resizeHotSlabs({d} MiB) failed: {t}", .{ target_mib, err });
        };
        self.refreshCachedStatsLocked();
    }

    fn hitRateHook(ctx: *anyopaque) f64 {
        const self = cast(ctx);
        self.stats_mu.lockUncancelable(self.io);
        defer self.stats_mu.unlock(self.io);
        return self.cached_breakdown.hot_hit_pct / 100.0;
    }

    fn refreshCachedStatsLocked(self: *NemoChonkBackend) void {
        const vb = self.adapter.vramBreakdown();
        const kv_used = self.adapter.cachedTokenCount();
        var used_mib = self.cached_vram_used_mib;
        var total_mib = self.cached_vram_total_mib;
        if (cuda.memInfo()) |mem| {
            used_mib = (mem.total - mem.free) >> 20;
            total_mib = mem.total >> 20;
        } else |err| {
            log.debug("nemochonk cuda.memInfo failed: {t}", .{err});
        }

        self.stats_mu.lockUncancelable(self.io);
        defer self.stats_mu.unlock(self.io);
        self.cached_breakdown = vb;
        self.cached_kv_used = kv_used;
        self.cached_vram_used_mib = used_mib;
        self.cached_vram_total_mib = total_mib;
    }

    /// Returns the advertised model identifier.
    pub fn modelName(self: *const NemoChonkBackend) []const u8 {
        return self.model_name;
    }

    /// Returns the configured maximum context length in tokens.
    pub fn maxContext(self: *const NemoChonkBackend) u32 {
        return self.adapter.eng.cfg.max_ctx;
    }

    /// True when Pixtral Vision weights were auto-detected in `model_dir` (`#128`).
    pub fn hasVision(self: *const NemoChonkBackend) bool {
        return self.has_vision;
    }

    /// Returns a thread-safe live telemetry snapshot for `/health`, `/v1/metrics`, and `/v1/capabilities`.
    pub fn telemetry(self: *NemoChonkBackend) hub_mod.TelemetrySnapshot {
        self.stats_mu.lockUncancelable(self.io);
        const vb = self.cached_breakdown;
        const kv_used = self.cached_kv_used;
        const used_mib = self.cached_vram_used_mib;
        const total_mib = self.cached_vram_total_mib;
        const dec_tps = self.last_decode_tps;
        const pre_tps = self.last_prefill_tps;
        self.stats_mu.unlock(self.io);

        const resident_pct: f64 = if (vb.total_experts > 0)
            @as(f64, @floatFromInt(vb.hot_slabs)) * 100.0 / @as(f64, @floatFromInt(vb.total_experts))
        else
            0.0;

        return .{
            .max_ctx = self.adapter.eng.cfg.max_ctx,
            .prefill_rows = self.adapter.prefill_chunk,
            .vram_used_mib = used_mib,
            .vram_total_mib = total_mib,
            .active_slots = self.active_requests.load(.acquire),
            .max_slots = 1,
            .queued_requests = self.queued_requests.load(.acquire),
            .kv_used_tokens = kv_used,
            .kv_total_tokens = self.adapter.eng.cfg.max_ctx,
            .shared_prefix_pages = 0,
            .aggregate_decode_tps = dec_tps,
            .aggregate_prefill_tps = pre_tps,
            .elastic_enabled = true,
            .auto_vram = self.auto_vram,
            .vram_ceiling_mib = self.vram_ceiling_mib,
            .moe_vram_mib = vb.hot_slabs_mib,
            .moe_host_mib = vb.cold_mmap_mib,
            .kv_vram_mib = vb.kv_dsa_mib,
            .kv_host_mib = 0,
            .moe_resident_pct = resident_pct,
            .moe_hit_rate = vb.hot_hit_pct / 100.0,
            .moe_policy = .wtinylfu,
            .vision_enabled = self.has_vision,
            .aux = self.arbiter.snapshot(),
            .vram_breakdown = .{
                .dense_mib = vb.dense_mib,
                .kv_dsa_mib = vb.kv_dsa_mib,
                .hot_slabs_mib = vb.hot_slabs_mib,
                .cold_mmap_mib = vb.cold_mmap_mib,
                .hot_hit_pct = vb.hot_hit_pct,
            },
        };
    }

    // -------------------------------------------------------------------------
    // LlmBackend vtable implementation (<= 160 lines of thin adapter glue)
    // -------------------------------------------------------------------------

    fn modelInfoImpl(ptr: *anyopaque) llm_backend.ModelInfo {
        const self = cast(ptr);
        return .{
            .model_name = self.model_name,
            .max_ctx = self.maxContext(),
            .mtp_depth = self.adapter.mtp_depth,
            .prefill_chunk = self.adapter.prefill_chunk,
            // Mistral 5 recommended sampling defaults: temperature=1.0, top_p=1.0, min_p=0.005 (greedy when temp=0).
            .default_chat_sampling = .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.005, .seed = 0 },
            .default_completion_sampling = .{ .temperature = 0.0, .top_p = 1.0, .top_k = 0, .min_p = 0.005, .seed = 0 },
            .random_seed_when_omitted = true,
        };
    }

    fn capabilitiesImpl(ptr: *anyopaque) llm_backend.Capabilities {
        const self = cast(ptr);
        return .{
            .vision = self.has_vision,
            .vqa_score = self.has_vision,
            .elastic_vram = true,
            .vram_arbiter = true,
            .sessions = true,
            .cache_control = true,
            .concurrent_http = true,
            .native_tool_calls = true,
        };
    }

    fn telemetryImpl(ptr: *anyopaque) hub_mod.TelemetrySnapshot {
        return cast(ptr).telemetry();
    }

    fn vramBreakdownImpl(ptr: *anyopaque) ?metrics.VramBreakdown {
        return cast(ptr).telemetry().vram_breakdown;
    }

    fn chatFormatImpl(ptr: *anyopaque, ra: Allocator, req: llm_backend.ChatFormatRequest) llm_backend.EncodeError![]u32 {
        const self = cast(ptr);
        const msgs = try buildTekkenMessages(ra, req.raw_messages, req.messages);

        var tools_json: ?[]u8 = null;
        if (req.tools) |tools| {
            if (tools.len > 0) {
                tools_json = try std.json.Stringify.valueAlloc(ra, tools, .{});
            }
        }

        var total_input_bytes: usize = if (tools_json) |tj| tj.len else 0;
        for (msgs) |m| {
            total_input_bytes += m.content.len + m.reasoning_content.len;
            for (m.tool_calls) |tc| total_input_bytes += tc.name.len + tc.arguments.len + tc.id.len;
        }
        if (self.tok.exceedsMaxContextBytes(total_input_bytes, self.maxContext())) {
            return error.ContextExceeded;
        }

        return self.tok.encodeChatMessages(ra, msgs, .{
            .reasoning_effort = req.reasoning_effort,
            .tools_json = tools_json,
            .add_generation_prompt = req.add_generation_prompt,
        });
    }

    fn encodeTextImpl(ptr: *anyopaque, ra: Allocator, text: []const u8, add_special: bool) llm_backend.EncodeError![]u32 {
        const self = cast(ptr);
        if (self.tok.exceedsMaxContextBytes(text.len, self.maxContext())) {
            return error.ContextExceeded;
        }
        return try self.tok.encode(ra, text, add_special);
    }

    fn prefillDeltaImpl(
        ptr: *anyopaque,
        req: llm_backend.GenerateRequest,
        sink: ?llm_backend.StreamSink,
    ) common.Error!common.GenerateStats {
        const self = cast(ptr);
        return self.dispatchGenerate(req, sink, &.{});
    }

    fn prefillMultimodalImpl(
        ptr: *anyopaque,
        req: llm_backend.GenerateRequest,
        sink: ?llm_backend.StreamSink,
    ) common.Error!common.GenerateStats {
        const self = cast(ptr);
        if (!self.has_vision) return error.CallbackFailed;
        return self.dispatchGenerate(req, sink, req.raw_images);
    }

    fn dispatchGenerate(
        self: *NemoChonkBackend,
        req: llm_backend.GenerateRequest,
        sink: ?llm_backend.StreamSink,
        raw_images: []const vision.RgbImage,
    ) common.Error!common.GenerateStats {
        const sampling_params = req.opts.sampling;
        const mask = tool_mask_mod.TekkenToolMask.init(
            req.opts.tool_mode,
            req.opts.allowed_tools,
            .{
                .tool_calls_id = self.tok.tool_calls_id,
                .call_id_tok = self.tok.call_id_tok,
                .args_id = self.tok.args_id,
                .think_open_id = self.tok.think_open_id,
                .think_close_id = self.tok.think_close_id,
                .eos_id = self.tok.eos_id,
            },
            req.opts.reasoning_effort != .off,
        );
        const need_hook = !sampling_params.isGreedy() or req.opts.include_entropy or mask.isEnabled();
        var samp_holder: SamplerAdapter = .{
            .sampler = sampler_mod.Sampler.init(sampling_params.seed),
            .params = sampling_params,
            .tok = &self.tok,
            .tool_mask = mask,
            .compute_entropy = req.opts.include_entropy or !sampling_params.isGreedy(),
        };
        var live_bridge: LiveMetricsBridge = if (req.live_metrics) |ms| .{ .ms = ms, .io = self.io } else .{ .ms = null, .io = self.io };
        const gen_req: nemochonk.serve_adapter.GenerateRequest = .{
            .max_tokens = req.opts.max_tokens,
            .eos_id = self.tok.eos_id,
            .is_greedy = sampling_params.isGreedy(),
            .sampler = if (need_hook) samp_holder.asHook() else null,
            .image_token_id = self.tok.image_token_id,
            .thinking_budget_tokens = req.opts.thinking_budget_tokens,
            .think_open_id = self.tok.think_open_id,
            .think_close_id = self.tok.think_close_id,
            .include_entropy = req.opts.include_entropy,
            .cache_namespace_hash = req.opts.cache_namespace_hash,
            .cache_ephemeral = req.opts.cache_policy == .ephemeral,
            .cache_pinned = req.opts.cache_policy == .pin,
            .progress = if (req.live_metrics != null) live_bridge.asHook() else null,
            .latent = .{ .steps = req.opts.latent_steps, .top_k = req.opts.latent_top_k, .temp = req.opts.latent_temp, .min_entropy = req.opts.latent_min_entropy, .stop_prob = req.opts.latent_stop_prob },
        };

        switch (req.kind) {
            .chat => {
                var driver: ChatTokenDriver = .{
                    .gpa = self.gpa,
                    .tok = &self.tok,
                    .sink = sink,
                    .parser = tokenizer.tekken.StreamParser.init(self.gpa),
                    .stop_matcher = common.StopMatcher.init(req.opts.stop_sequences),
                };
                defer driver.deinit();

                const gen_res = self.runLockedGenerate(req.prompt_ids, raw_images, req.session_id, gen_req, driver.asTokenSink()) catch |err| {
                    return mapAdapterError(err);
                };
                driver.finish() catch |err| return mapStreamError(err);
                return toCommonStats(gen_res, driver.parser.thinking_tokens);
            },
            .completion => {
                var driver: CompletionTokenDriver = .{
                    .gpa = self.gpa,
                    .tok = &self.tok,
                    .sink = sink,
                    .stop_matcher = common.StopMatcher.init(req.opts.stop_sequences),
                };
                defer driver.deinit();

                const gen_res = self.runLockedGenerate(req.prompt_ids, raw_images, req.session_id, gen_req, driver.asTokenSink()) catch |err| {
                    return mapAdapterError(err);
                };
                driver.finish() catch |err| return mapStreamError(err);
                return toCommonStats(gen_res, 0);
            },
        }
    }

    fn arbiterImpl(ptr: *anyopaque) ?*vram_arbiter.VramArbiter {
        return &cast(ptr).arbiter;
    }

    fn vramStatusImpl(ptr: *anyopaque) ?vram_arbiter.StatusSnapshot {
        return cast(ptr).arbiter.statusSnapshot();
    }

    fn elasticStatusImpl(ptr: *anyopaque) ?llm_backend.ElasticStatus {
        const self = cast(ptr);
        const t = self.telemetry();
        const vb = t.vram_breakdown orelse metrics.VramBreakdown{};
        self.stats_mu.lockUncancelable(self.io);
        const hot_slabs = self.cached_breakdown.hot_slabs;
        const total_experts = self.cached_breakdown.total_experts;
        self.stats_mu.unlock(self.io);
        return .{
            .vram_moe_mib = vb.hot_slabs_mib,
            .host_mirror_mib = vb.cold_mmap_mib,
            .allocated_slabs = hot_slabs,
            .max_slabs = self.adapter.max_hot_slabs,
            .resident_experts = hot_slabs,
            .total_experts = total_experts,
            .policy = .wtinylfu,
            .active_policy = .wtinylfu,
            .hit_rate = vb.hot_hit_pct / 100.0,
            .vram_ceiling_mib = t.vram_ceiling_mib,
            .vram_used_mib = t.vram_used_mib,
            .vram_breakdown = vb,
        };
    }

    fn resizeElasticImpl(
        ptr: *anyopaque,
        req: llm_backend.ElasticResizeRequest,
    ) llm_backend.ElasticResizeError!llm_backend.ElasticResizeResult {
        const self = cast(ptr);
        const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        if (req.vram_ceiling_mib) |c| {
            self.vram_ceiling_mib = @min(c, self.arbiter.hard_ceiling_mib);
        }
        if (req.auto_vram) |av| {
            self.auto_vram = av;
        }
        if (req.vram_ceiling_mib != null or req.auto_vram != null) {
            self.arbiter.setBounds(req.vram_ceiling_mib, null, null, null, req.auto_vram);
        }
        const max_moe_mib = self.adapter.maxHotSlabsMib();
        const target_moe: ?u64 = if (req.moe_vram_mib) |m|
            m
        else if (req.free_mib) |f|
            (if (f >= max_moe_mib) 0 else max_moe_mib - f)
        else
            null;
        if (target_moe) |m| {
            setMoeMibHook(self, m, true);
        }
        const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
        const t = self.telemetry();
        const vb = t.vram_breakdown orelse metrics.VramBreakdown{};
        self.stats_mu.lockUncancelable(self.io);
        const slabs = self.cached_breakdown.hot_slabs;
        self.stats_mu.unlock(self.io);
        return .{
            .target_moe_mib = target_moe orelse vb.hot_slabs_mib,
            .actual_moe_mib = vb.hot_slabs_mib,
            .allocated_slabs = slabs,
            .resident_experts = slabs,
            .elapsed_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), t1 - t0))) / 1e6,
            .policy = .lru,
            .auto_vram = t.auto_vram,
            .vram_ceiling_mib = t.vram_ceiling_mib,
            .vram_used_mib = t.vram_used_mib,
        };
    }

    fn applyVramPolicyImpl(ptr: *anyopaque, upd: llm_backend.VramPolicyUpdate) ?vram_arbiter.StatusSnapshot {
        const self = cast(ptr);
        const st = llm_backend.applyPolicyToArbiter(&self.arbiter, self.io, upd);
        if (upd.ceiling_mib != null) self.vram_ceiling_mib = self.arbiter.vram_ceiling_mib;
        if (upd.auto_vram != null) self.auto_vram = self.arbiter.auto_vram_enabled;
        return st;
    }

    fn applyVramWorkflowsImpl(ptr: *anyopaque, upd: llm_backend.VramWorkflowsUpdate) ?vram_arbiter.StatusSnapshot {
        return llm_backend.applyWorkflowsToArbiter(&cast(ptr).arbiter, upd);
    }

    fn wantsWatchdogImpl(_: *anyopaque, _: bool) bool {
        return true;
    }

    fn tickAutoVramImpl(ptr: *anyopaque, now_ms: i64) void {
        const self = cast(ptr);
        if (!self.auto_vram and !self.arbiter.auto_vram_enabled) return;
        _ = self.arbiter.tickAutoVram(now_ms);
    }

    fn cancelActiveImpl(ptr: *anyopaque) bool {
        const self = cast(ptr);
        const busy = self.active_requests.load(.acquire) > 0;
        self.cancel_requested.store(true, .release);
        return busy;
    }

    /// Handles `/v1/sessions*` (list/create/fork/merge/delete) and `/v1/cache*` control RPCs (`#129`).
    fn runControlImpl(ptr: *anyopaque, op: hub_mod.ControlOp) hub_mod.ControlResult {
        const self = cast(ptr);
        return switch (op) {
            .list_sessions => blk: {
                self.engine_mu.lockUncancelable(self.io);
                defer self.engine_mu.unlock(self.io);
                var count: usize = 0;
                for (self.adapter.store.entries.items) |*e| {
                    if (e.explicit) count += 1;
                }
                const list = self.gpa.alloc(scheduler.SessionInfo, count) catch break :blk .{ .err = error.OutOfMemory };
                var idx: usize = 0;
                for (self.adapter.store.entries.items) |*e| {
                    if (!e.explicit) continue;
                    list[idx] = self.buildSessionInfoLocked(e);
                    idx += 1;
                }
                break :blk .{ .list = list };
            },
            .create_session => |cs| blk: {
                var vis_lease: ?vram_arbiter.Lease = null;
                if (cs.raw_images.len > 0) {
                    if (!self.has_vision) break :blk .{ .err = error.VisionNotConfigured };
                    const est_bytes = vision.PixtralEncoder.estimateVramBytes(cs.raw_images, .q8_tf32);
                    const lease = self.arbiter.acquire(.vision, est_bytes, self.nowMs());
                    if (!lease.granted) break :blk .{ .err = error.OutOfMemory };
                    vis_lease = lease;
                }
                defer if (vis_lease) |lease| self.arbiter.release(lease, false, self.nowMs());

                self.engine_mu.lockUncancelable(self.io);
                defer {
                    self.refreshCachedStatsLocked();
                    self.engine_mu.unlock(self.io);
                }
                self.context.setCurrent() catch break :blk .{ .err = error.CallbackFailed };

                var eff_prompt: []const u32 = cs.tokens;
                var expanded_owned: ?[]u32 = null;
                defer if (expanded_owned) |buf| self.gpa.free(buf);
                var embeds_owned: ?[][nemochonk.engine.dim]f32 = null;
                defer if (embeds_owned) |buf| self.gpa.free(buf);

                if (cs.raw_images.len > 0) {
                    const prep = self.encodeAndExpandImagesLocked(cs.tokens, cs.raw_images) catch |err| {
                        break :blk .{ .err = mapSessionError(err) };
                    };
                    expanded_owned = prep.expanded;
                    embeds_owned = prep.embeds;
                    eff_prompt = prep.expanded;
                }

                const sid = self.adapter.createSession(eff_prompt, embeds_owned, self.tok.image_token_id) catch |err| {
                    break :blk .{ .err = mapSessionError(err) };
                };
                const entry = self.adapter.store.findExplicit(sid) orelse break :blk .{ .err = error.SessionNotFound };
                break :blk .{ .created = self.buildSessionInfoLocked(entry) };
            },
            .fork_session => |sid| blk: {
                const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
                self.engine_mu.lockUncancelable(self.io);
                defer self.engine_mu.unlock(self.io);
                const child_id = self.adapter.forkSession(sid) catch |err| {
                    break :blk .{ .err = switch (err) {
                        error.SessionNotFound => error.SessionNotFound,
                        else => error.OutOfMemory,
                    } };
                };
                const child = self.adapter.store.findExplicit(child_id) orelse break :blk .{ .err = error.SessionNotFound };
                const info = self.buildSessionInfoLocked(child);
                const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
                break :blk .{ .forked = .{
                    .id = child_id,
                    .parent_id = sid,
                    .token_count = info.token_count,
                    .shared_pages = info.shared_pages,
                    .private_pages = info.private_pages,
                    .fork_us = @as(f64, @floatFromInt(@max(@as(i96, 1), t1 - t0))) / 1e3,
                    .in_vram = false,
                } };
            },
            .merge_sessions => |m| blk: {
                const t0 = std.Io.Clock.awake.now(self.io).nanoseconds;
                self.engine_mu.lockUncancelable(self.io);
                defer {
                    self.refreshCachedStatsLocked();
                    self.engine_mu.unlock(self.io);
                }
                self.context.setCurrent() catch break :blk .{ .err = error.CallbackFailed };
                const mr = self.adapter.mergeSessions(m.ids, m.sep) catch |err| {
                    break :blk .{ .err = mapSessionError(err) };
                };
                const t1 = std.Io.Clock.awake.now(self.io).nanoseconds;
                break :blk .{ .merged = .{
                    .id = mr.id,
                    .base_session_id = mr.base_session_id,
                    .token_count = mr.token_count,
                    .reused_tokens = mr.reused_tokens,
                    .replayed_tokens = mr.replayed_tokens,
                    .merge_ms = @as(f64, @floatFromInt(@max(@as(i96, 1), t1 - t0))) / 1e6,
                } };
            },
            .delete_session => |sid| blk: {
                self.engine_mu.lockUncancelable(self.io);
                defer self.engine_mu.unlock(self.io);
                self.adapter.deleteSession(sid) catch break :blk .{ .err = error.SessionNotFound };
                break :blk .deleted;
            },
            .get_cache_stats => blk: {
                self.engine_mu.lockUncancelable(self.io);
                defer self.engine_mu.unlock(self.io);
                const st = self.adapter.store.stats();
                break :blk .{ .cache_stats = .{
                    .radix = .{
                        .cached_pages = @intCast((st.total_tokens + 63) / 64),
                        .pinned_pages = @intCast((st.pinned_tokens + 63) / 64),
                        .checkpoints = st.total_entries,
                        .checkpoint_bytes = st.unique_bytes,
                        .max_checkpoint_bytes = st.max_host_bytes,
                    },
                    .disk = if (self.adapter.disk_cache) |dc| disk_cache.Stats.fromCheckpointStore(dc.stats()) else .{},
                } };
            },
            .evict_cache_namespace => |ns_hash| blk: {
                self.engine_mu.lockUncancelable(self.io);
                defer self.engine_mu.unlock(self.io);
                const ev = self.adapter.store.evictNamespace(ns_hash);
                const disk_freed: u64 = if (self.adapter.disk_cache) |dc| dc.evictNamespace(ns_hash) else 0;
                break :blk .{ .cache_evicted = .{
                    .ram_pages_freed = @intCast((ev.tokens_freed + 63) / 64),
                    .ram_checkpoints_freed = ev.entries_freed,
                    .ram_bytes_freed = ev.bytes_freed,
                    .disk_bytes_freed = disk_freed,
                } };
            },
            .pin_cache_namespace => |p| blk: {
                self.engine_mu.lockUncancelable(self.io);
                defer self.engine_mu.unlock(self.io);
                const upd = self.adapter.store.pinNamespace(p.ns_hash, p.pinned);
                const disk_upd: u32 = if (self.adapter.disk_cache) |dc| dc.pinNamespace(p.ns_hash, p.pinned) else 0;
                break :blk .{ .cache_pinned = .{ .ram_nodes_updated = upd, .disk_blocks_updated = disk_upd } };
            },
            else => .none,
        };
    }

    /// Native 1-pass Pixtral `VQAScore` (`POST /v1/vision/score`, `#131`):
    /// encodes `image` once under an ephemeral `.vision` lease (`0 MiB` at rest),
    /// prefills the shared image prefix once, then evaluates each clause suffix
    /// with a single forward pass + direct 8-byte `"Yes"`/`"No"` logit softmax.
    fn scoreVisionImpl(
        ptr: *anyopaque,
        ra: Allocator,
        image: *const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []llm_backend.VisionClauseScore,
    ) common.Error!void {
        const self = cast(ptr);
        if (!self.has_vision) return error.CallbackFailed;
        if (clauses.len == 0 or out_scores.len < clauses.len) return error.EmptyPrompt;

        const yes_id = resolveTekkenAnswerTokenId(&self.tok, ra, "Yes", " Yes") orelse return error.CallbackFailed;
        const no_id = resolveTekkenAnswerTokenId(&self.tok, ra, "No", " No") orelse return error.CallbackFailed;

        const img_arr = [_]vision.RgbImage{image.*};
        const est_bytes = vision.PixtralEncoder.estimateVramBytes(&img_arr, .q8_tf32);
        const lease = self.arbiter.acquire(.vision, est_bytes, self.nowMs());
        if (!lease.granted) return error.OutOfMemory;
        defer self.arbiter.release(lease, false, self.nowMs());

        _ = self.queued_requests.fetchAdd(1, .acq_rel);
        self.engine_mu.lockUncancelable(self.io);
        _ = self.queued_requests.fetchSub(1, .acq_rel);
        _ = self.active_requests.fetchAdd(1, .acq_rel);
        defer {
            self.refreshCachedStatsLocked();
            _ = self.active_requests.fetchSub(1, .acq_rel);
            self.engine_mu.unlock(self.io);
        }

        self.context.setCurrent() catch return error.CallbackFailed;

        const pe = self.ensurePixtralEncoderLocked() catch |err| return mapAdapterError(err);
        const encoded = pe.encodeBatch(self.gpa, &img_arr, self.adapter.eng.stream, null) catch |err| switch (err) {
            error.OutOfMemory, error.VramLimitExceeded => return error.OutOfMemory,
            else => return error.CallbackFailed,
        };
        defer {
            for (encoded) |*img| img.deinit(self.gpa);
            self.gpa.free(encoded);
        }

        const enc0 = encoded[0];
        const nt = enc0.nTokens();
        const flat_embeds = try ra.alloc([nemochonk.engine.dim]f32, nt);
        const src_rows: []const [nemochonk.engine.dim]f32 = @alignCast(std.mem.bytesAsSlice([nemochonk.engine.dim]f32, std.mem.sliceAsBytes(enc0.embd)));
        @memcpy(flat_embeds, src_rows[0..nt]);

        // Build shared image prefix: `<s>[MODEL_SETTINGS]{"reasoning_effort":null}[/MODEL_SETTINGS][INST]<grid>`.
        var base_prefix: std.ArrayList(u32) = .empty;
        defer base_prefix.deinit(ra);
        try base_prefix.append(ra, self.tok.bos_id);
        try base_prefix.append(ra, self.tok.settings_open_id);
        try self.tok.encodeInto(ra, "{\"reasoning_effort\":null}", &base_prefix);
        try base_prefix.append(ra, self.tok.settings_close_id);
        try base_prefix.append(ra, self.tok.inst_open_id);
        try self.tok.appendImageGrid(ra, .{ .nx = enc0.nx, .ny = enc0.ny }, &base_prefix);

        // Build compact per-clause suffixes: `<clause prompt>[/INST]`.
        const suffixes = try ra.alloc([]const u32, clauses.len);
        for (clauses, 0..) |clause, i| {
            const prompt_txt = try vision_http.formatClausePrompt(ra, clause);
            var suf: std.ArrayList(u32) = .empty;
            errdefer suf.deinit(ra);
            try self.tok.encodeInto(ra, prompt_txt, &suf);
            try suf.append(ra, self.tok.inst_close_id);
            suffixes[i] = try suf.toOwnedSlice(ra);
        }

        const raw_logits = try ra.alloc([2]f32, clauses.len);
        self.adapter.scoreVisionClauses(
            base_prefix.items,
            flat_embeds,
            self.tok.image_token_id,
            suffixes,
            yes_id,
            no_id,
            raw_logits,
        ) catch |err| return mapAdapterError(err);

        for (raw_logits, 0..) |pair, i| {
            out_scores[i] = .{
                .logit_yes = pair[0],
                .logit_no = pair[1],
                .p_yes = vision_http.calibrateYesProbability(pair[0], pair[1]),
            };
        }
    }

    fn buildSessionInfoLocked(self: *const NemoChonkBackend, e: *const nemochonk.session_store.SessionEntry) scheduler.SessionInfo {
        const pages = (e.tokens.len + 63) / 64;
        const shared: usize = if (e.isShared()) pages else 0;
        const is_live = self.adapter.cached_tokens.items.len == e.tokens.len and
            self.adapter.cached_vision_hash == e.vision_hash and
            std.mem.eql(u32, self.adapter.cached_tokens.items, e.tokens);
        return .{
            .id = e.id,
            .parent_id = e.parent_id,
            .token_count = e.tokens.len,
            .kv_pos = e.tokens.len,
            .total_pages = pages,
            .shared_pages = shared,
            .private_pages = pages - shared,
            .resident_slot = if (is_live) 0 else null,
            .busy = false,
        };
    }

    const ExpandedVision = struct {
        expanded: []u32,
        embeds: [][nemochonk.engine.dim]f32,
    };

    fn encodeAndExpandImagesLocked(
        self: *NemoChonkBackend,
        prompt_ids: []const u32,
        raw_images: []const vision.RgbImage,
    ) nemochonk.serve_adapter.Error!ExpandedVision {
        const pe = try self.ensurePixtralEncoderLocked();
        const encoded = pe.encodeBatch(self.gpa, raw_images, self.adapter.eng.stream, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.VramLimitExceeded => return error.VramLimitExceeded,
            else => return error.CallbackFailed,
        };
        defer {
            for (encoded) |*img| img.deinit(self.gpa);
            self.gpa.free(encoded);
        }

        const grids = try self.gpa.alloc(tokenizer.tekken.ImageGrid, encoded.len);
        defer self.gpa.free(grids);
        var total_img_toks: usize = 0;
        for (encoded, 0..) |img, i| {
            grids[i] = .{ .nx = img.nx, .ny = img.ny };
            total_img_toks += img.nTokens();
        }

        const expanded = try self.tok.expandImagePlaceholders(self.gpa, prompt_ids, grids);
        errdefer self.gpa.free(expanded);
        if (expanded.len >= self.maxContext()) return error.ContextExceeded;

        const flat_embeds = try self.gpa.alloc([nemochonk.engine.dim]f32, total_img_toks);
        var cursor: usize = 0;
        for (encoded) |img| {
            const nt: usize = img.nTokens();
            const src_rows: []const [nemochonk.engine.dim]f32 = @alignCast(std.mem.bytesAsSlice([nemochonk.engine.dim]f32, std.mem.sliceAsBytes(img.embd)));
            @memcpy(flat_embeds[cursor .. cursor + nt], src_rows[0..nt]);
            cursor += nt;
        }
        return .{ .expanded = expanded, .embeds = flat_embeds };
    }

    fn nowMs(self: *const NemoChonkBackend) i64 {
        return @intCast(@divTrunc(std.Io.Clock.awake.now(self.io).nanoseconds, std.time.ns_per_ms));
    }

    fn ensurePixtralEncoderLocked(self: *NemoChonkBackend) nemochonk.serve_adapter.Error!*vision.PixtralEncoder {
        if (self.pixtral_enc) |*pe| {
            pe.vram_ceiling_bytes = self.vram_ceiling_mib << 20;
            return pe;
        }
        var pe = vision.PixtralEncoder.open(self.gpa, self.io, self.model_dir, .q8_tf32, 0) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.VramLimitExceeded => return error.VramLimitExceeded,
            else => return error.CallbackFailed,
        };
        pe.vram_ceiling_bytes = self.vram_ceiling_mib << 20;
        self.pixtral_enc = pe;
        return &self.pixtral_enc.?;
    }

    fn runLockedGenerate(
        self: *NemoChonkBackend,
        prompt_ids: []const u32,
        raw_images: []const vision.RgbImage,
        session_id: ?scheduler.SessionId,
        gen_req_in: nemochonk.serve_adapter.GenerateRequest,
        sink: nemochonk.serve_adapter.TokenSink,
    ) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.GenerateResult {
        // Acquire ephemeral VramArbiter lease for Pixtral Vision BEFORE locking `engine_mu`
        // so elastic MoE slab shrink (if ever needed) cannot deadlock on `engine_mu`.
        var vis_lease: ?vram_arbiter.Lease = null;
        if (raw_images.len > 0) {
            const est_bytes = vision.PixtralEncoder.estimateVramBytes(raw_images, .q8_tf32);
            const lease = self.arbiter.acquire(.vision, est_bytes, self.nowMs());
            if (!lease.granted) return error.VramLimitExceeded;
            vis_lease = lease;
        }
        defer if (vis_lease) |lease| {
            self.arbiter.release(lease, false, self.nowMs());
        };

        _ = self.queued_requests.fetchAdd(1, .acq_rel);
        self.engine_mu.lockUncancelable(self.io);
        _ = self.queued_requests.fetchSub(1, .acq_rel);
        _ = self.active_requests.fetchAdd(1, .acq_rel);
        defer {
            self.refreshCachedStatsLocked();
            _ = self.active_requests.fetchSub(1, .acq_rel);
            self.engine_mu.unlock(self.io);
        }

        try self.context.setCurrent();

        self.cancel_requested.store(false, .release);
        var gen_req = gen_req_in;
        gen_req.cancel_flag = &self.cancel_requested;
        var eff_prompt: []const u32 = prompt_ids;
        var expanded_owned: ?[]u32 = null;
        defer if (expanded_owned) |buf| self.gpa.free(buf);
        var embeds_owned: ?[][nemochonk.engine.dim]f32 = null;
        defer if (embeds_owned) |buf| self.gpa.free(buf);
        var session_combined: ?[]u32 = null;
        defer if (session_combined) |buf| self.gpa.free(buf);

        if (raw_images.len > 0) {
            const prep = try self.encodeAndExpandImagesLocked(prompt_ids, raw_images);
            expanded_owned = prep.expanded;
            embeds_owned = prep.embeds;
            eff_prompt = prep.expanded;
            gen_req.vision_embeds = prep.embeds;
            gen_req.image_token_id = self.tok.image_token_id;
        }

        if (session_id) |sid| {
            const sess = self.adapter.store.findExplicit(sid) orelse return error.SessionNotFound;
            const already_full = eff_prompt.len > sess.tokens.len and
                std.mem.eql(u32, eff_prompt[0..sess.tokens.len], sess.tokens);
            if (!already_full) {
                const delta = stripTekkenTurnPrefix(eff_prompt, self.tok.bos_id, self.tok.settings_open_id, self.tok.settings_close_id);
                if (delta.len == 0) return error.EmptyPrompt;
                if (sess.tokens.len + delta.len >= self.maxContext()) return error.ContextExceeded;
                const combined = try self.gpa.alloc(u32, sess.tokens.len + delta.len);
                session_combined = combined;
                @memcpy(combined[0..sess.tokens.len], sess.tokens);
                @memcpy(combined[sess.tokens.len..], delta);
                eff_prompt = combined;
            }
        }

        const res = try self.adapter.generate(eff_prompt, gen_req, sink);
        if (session_id) |sid| {
            try self.adapter.snapshotLiveIntoSession(sid);
        }

        self.stats_mu.lockUncancelable(self.io);
        if (res.tok_per_sec > 0) self.last_decode_tps = res.tok_per_sec;
        if (res.prompt_per_second > 0) self.last_prefill_tps = res.prompt_per_second;
        self.stats_mu.unlock(self.io);

        return res;
    }
};

fn mapAdapterError(err: nemochonk.serve_adapter.Error) common.Error {
    return switch (err) {
        error.ContextFull, error.ContextExceeded => error.ContextExceeded,
        error.EmptyPrompt => error.EmptyPrompt,
        error.OutOfMemory, error.VramLimitExceeded => error.OutOfMemory,
        else => error.CallbackFailed,
    };
}

fn mapStreamError(err: anyerror) common.Error {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.CallbackFailed,
    };
}

fn mapSessionError(err: nemochonk.serve_adapter.Error) scheduler.Error {
    return switch (err) {
        error.SessionNotFound => error.SessionNotFound,
        error.EmptyMerge => error.EmptyMerge,
        error.EmptyPrompt => error.EmptyPrompt,
        error.ContextFull, error.ContextExceeded => error.ContextExceeded,
        error.OutOfMemory, error.VramLimitExceeded => error.OutOfMemory,
        else => error.CallbackFailed,
    };
}

fn resolveTekkenAnswerTokenId(
    tok: *const TekkenTokenizer,
    ra: Allocator,
    primary: []const u8,
    fallback: []const u8,
) ?u32 {
    if (tok.encode(ra, primary, false)) |ids| {
        if (ids.len >= 1) return ids[0];
    } else |err| {
        log.debug("primary Tekken answer token encode failed for '{s}': {t}", .{ primary, err });
    }
    if (tok.encode(ra, fallback, false)) |ids| {
        if (ids.len >= 1) return ids[0];
    } else |err| {
        log.debug("fallback Tekken answer token encode failed for '{s}': {t}", .{ fallback, err });
    }
    return null;
}

/// Strips leading `<s>` and optional `[MODEL_SETTINGS]...[/MODEL_SETTINGS]` header
/// when appending a delta turn onto an existing persistent session (`#129`).
pub fn stripTekkenTurnPrefix(
    tokens: []const u32,
    bos_id: u32,
    settings_open_id: u32,
    settings_close_id: u32,
) []const u32 {
    var pos: usize = 0;
    if (pos < tokens.len and tokens[pos] == bos_id) pos += 1;
    if (pos < tokens.len and tokens[pos] == settings_open_id) {
        var j = pos + 1;
        while (j < tokens.len) : (j += 1) {
            if (tokens[j] == settings_close_id) {
                pos = j + 1;
                break;
            }
        }
    }
    return tokens[pos..];
}

fn toCommonStats(r: nemochonk.serve_adapter.GenerateResult, thinking_tokens: u32) common.GenerateStats {
    return .{
        .prompt_tokens = r.prompt_tokens,
        .cached_tokens = r.cached_tokens,
        .completion_tokens = r.completion_tokens,
        .thinking_tokens = thinking_tokens,
        .ttft_ms = r.ttft_ms,
        .prompt_per_second = r.prompt_per_second,
        .decode_ms = r.decode_ms,
        .tok_per_sec = r.tok_per_sec,
        .mtp_drafted = r.mtp_drafted,
        .mtp_accepted = r.mtp_accepted,
        .finish_reason = if (r.hit_length) .length else .stop,
        .first_step_entropy = r.first_step_entropy,
        .mean_entropy = r.mean_entropy,
        .latent_steps_used = r.latent_steps_used,
    };
}

/// Converts OpenAI JSON messages (and optional extracted multimodal content parts)
/// into Tekken v15 `ChatMessage`s inside an arena.
pub fn buildTekkenMessages(
    ra: Allocator,
    raw_msgs: []const openai.MessageJson,
    parsed_msgs: []const tokenizer.ChatMessage,
) Allocator.Error![]tokenizer.tekken.ChatMessage {
    const out = try ra.alloc(tokenizer.tekken.ChatMessage, raw_msgs.len);
    for (raw_msgs, out, 0..) |src, *dst, i| {
        const content_slice: []const u8 = (try openai.extractMessageText(ra, src.content)) orelse "";
        const content_parts: []const tokenizer.ContentPart = if (i < parsed_msgs.len) parsed_msgs[i].content_parts else &.{};
        var calls_slice: []const tokenizer.tekken.ChatToolCall = &.{};
        if (src.tool_calls) |calls| {
            if (calls.len > 0) {
                const dst_calls = try ra.alloc(tokenizer.tekken.ChatToolCall, calls.len);
                for (calls, dst_calls) |c, *dc| {
                    const args_str: []const u8 = if (c.function.arguments) |av| switch (av) {
                        .string => |s| s,
                        .null => "{}",
                        else => try std.json.Stringify.valueAlloc(ra, av, .{}),
                    } else "{}";
                    dc.* = .{
                        .id = c.id orelse "",
                        .name = c.function.name,
                        .arguments = args_str,
                    };
                }
                calls_slice = dst_calls;
            }
        }
        dst.* = .{
            .role = src.role,
            .content = content_slice,
            .content_parts = content_parts,
            .reasoning_content = src.reasoning_content orelse "",
            .tool_calls = calls_slice,
            .tool_call_id = src.tool_call_id orelse "",
            .name = src.name orelse "",
        };
    }
    return out;
}

const SamplerAdapter = struct {
    sampler: sampler_mod.Sampler,
    params: sampler_mod.Params,
    tok: *const TekkenTokenizer,
    tool_mask: tool_mask_mod.TekkenToolMask = .{},
    compute_entropy: bool = false,

    fn asHook(self: *SamplerAdapter) nemochonk.serve_adapter.SampleHook {
        return .{
            .ctx = self,
            .sampleFn = sampleFn,
            .sampleTopKFn = sampleTopKFn,
            .needsHostLogitsFn = needsHostLogitsFn,
            .blocksTop1Fn = blocksTop1Fn,
            .triggersBoundaryFn = triggersBoundaryFn,
            .onCommittedFn = onCommittedFn,
        };
    }

    fn castSelf(ctx: *anyopaque) *SamplerAdapter {
        return @ptrCast(@alignCast(ctx));
    }

    fn sampleTopKFn(ctx: *anyopaque, ids: []const u32, vals: []const f32, pos: usize, in_thinking: bool) ?nemochonk.serve_adapter.SampleOutcome {
        const self = castSelf(ctx);
        if (self.tool_mask.isEnabled() and !in_thinking) return null;
        var ent: f32 = std.math.nan(f32);
        const tok = self.sampler.sampleFromTopK(ids, vals, self.params, pos, if (self.compute_entropy) &ent else null) orelse return null;
        return .{ .token = tok, .entropy = ent };
    }

    fn sampleFn(ctx: *anyopaque, logits: []f32, pos: usize, in_thinking: bool) nemochonk.serve_adapter.SampleOutcome {
        const self = castSelf(ctx);
        if (self.tool_mask.isEnabled() and !in_thinking) {
            self.tool_mask.applyMask(logits, self.tok.id_to_bytes, self.tok.is_special, in_thinking);
        }
        if (self.compute_entropy) {
            const res = self.sampler.sampleAtWithEntropy(logits, self.params, pos);
            return .{ .token = res.token, .entropy = res.entropy };
        }
        return .{ .token = self.sampler.sampleAt(logits, self.params, pos) };
    }

    fn needsHostLogitsFn(ctx: *anyopaque, in_thinking: bool) bool {
        return castSelf(ctx).tool_mask.needsHostLogits(in_thinking);
    }

    fn blocksTop1Fn(ctx: *anyopaque, top1_tok: u32, in_thinking: bool) bool {
        return castSelf(ctx).tool_mask.blocksTop1(top1_tok, in_thinking);
    }

    fn triggersBoundaryFn(ctx: *anyopaque, tok_id: u32, in_thinking: bool) bool {
        return castSelf(ctx).tool_mask.triggersBoundary(tok_id, in_thinking);
    }

    fn onCommittedFn(ctx: *anyopaque, tok_id: u32, in_thinking: bool) void {
        const self = castSelf(ctx);
        self.tool_mask.onToken(tok_id, self.tok.piece(tok_id), in_thinking);
    }
};

const LiveMetricsBridge = struct {
    ms: ?*metrics.MetricsStore,
    io: std.Io,

    fn asHook(self: *LiveMetricsBridge) nemochonk.serve_adapter.ProgressHook {
        return .{ .ctx = self, .onPrefillStartFn = onPrefillStart, .onPrefillChunkFn = onPrefillChunk, .onDecodeStartFn = onDecodeStart, .onDecodeTokenFn = onDecodeToken };
    }
    fn onPrefillStart(ctx: *anyopaque, total_new: u32, cached: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.beginPrefill(total_new, cached, metrics.nowMs(s.io));
    }
    fn onPrefillChunk(ctx: *anyopaque, done: u32, _: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.updatePrefill(done, metrics.nowMs(s.io));
    }
    fn onDecodeStart(ctx: *anyopaque) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.beginDecode(metrics.nowMs(s.io));
    }
    fn onDecodeToken(ctx: *anyopaque, gen: u32) void {
        const s: *LiveMetricsBridge = @ptrCast(@alignCast(ctx));
        if (s.ms) |m| m.updateDecode(gen, metrics.nowMs(s.io));
    }
};

/// Streams Tekken v15 `[THINK]`, content (stop-matched), and `[TOOL_CALLS]` directly
/// into a unified `llm_backend.StreamSink` (serving both SSE and non-streaming JSON).
const ChatTokenDriver = struct {
    gpa: Allocator,
    tok: *const TekkenTokenizer,
    sink: ?llm_backend.StreamSink,
    parser: tokenizer.tekken.StreamParser,
    stop_matcher: common.StopMatcher,

    fn deinit(self: *ChatTokenDriver) void {
        self.stop_matcher.deinit(self.gpa);
        self.parser.deinit();
    }

    fn asTokenSink(self: *ChatTokenDriver) nemochonk.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }

    fn onReasoning(self: *ChatTokenDriver, text: []const u8) anyerror!void {
        if (self.sink) |s| try s.emitDelta(.reasoning, text);
    }

    fn onContent(self: *ChatTokenDriver, text: []const u8) anyerror!void {
        const delta_sink: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
        _ = try self.stop_matcher.push(self.gpa, .content, text, delta_sink);
    }

    fn onToolCall(self: *ChatTokenDriver, idx: u32, call: *const tokenizer.tekken.ParsedToolCall) anyerror!void {
        const s = self.sink orelse return;
        const tc: tool_call.ToolCall = .{
            .id = call.id,
            .name = call.name,
            .arguments = call.arguments,
        };
        try s.emitToolCall(idx, &tc);
    }

    fn onToken(ctx: *anyopaque, tid: u32) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.TokenAction {
        const self: *ChatTokenDriver = @ptrCast(@alignCast(ctx));
        self.parser.feedToken(self.tok, tid, self, onReasoning, onContent, onToolCall) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.CallbackFailed,
        };
        return if (self.stop_matcher.matched) .stop else .cont;
    }

    fn finish(self: *ChatTokenDriver) anyerror!void {
        try self.parser.finish(self, onReasoning, onContent, onToolCall);
        const delta_sink: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
        try self.stop_matcher.flush(delta_sink);
    }
};

/// Streams raw Tekken UTF-8 pieces (skipping special tokens, stop-matched) into
/// a unified `llm_backend.StreamSink` for `/v1/completions`.
const CompletionTokenDriver = struct {
    gpa: Allocator,
    tok: *const TekkenTokenizer,
    sink: ?llm_backend.StreamSink,
    utf8_dec: tokenizer.tekken.Utf8StreamDecoder = .{},
    utf8_buf: std.ArrayList(u8) = .empty,
    stop_matcher: common.StopMatcher,

    fn deinit(self: *CompletionTokenDriver) void {
        self.stop_matcher.deinit(self.gpa);
        self.utf8_buf.deinit(self.gpa);
    }

    fn asTokenSink(self: *CompletionTokenDriver) nemochonk.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }

    fn onToken(ctx: *anyopaque, tid: u32) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.TokenAction {
        const self: *CompletionTokenDriver = @ptrCast(@alignCast(ctx));
        if (tid >= self.tok.vocab_size or self.tok.is_special[tid]) return .cont;
        self.utf8_buf.clearRetainingCapacity();
        try self.utf8_dec.push(self.gpa, self.tok.piece(tid), &self.utf8_buf);
        if (self.utf8_buf.items.len > 0) {
            const delta_sink: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
            _ = self.stop_matcher.push(self.gpa, .content, self.utf8_buf.items, delta_sink) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.CallbackFailed,
            };
        }
        return if (self.stop_matcher.matched) .stop else .cont;
    }

    fn finish(self: *CompletionTokenDriver) anyerror!void {
        const delta_sink: ?common.DeltaSink = if (self.sink) |s| s.asDeltaSink() else null;
        self.utf8_buf.clearRetainingCapacity();
        try self.utf8_dec.flush(self.gpa, &self.utf8_buf);
        if (self.utf8_buf.items.len > 0) {
            _ = try self.stop_matcher.push(self.gpa, .content, self.utf8_buf.items, delta_sink);
        }
        try self.stop_matcher.flush(delta_sink);
    }
};

test "buildTekkenMessages converts OpenAI tool_calls and tool results" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ra = arena.allocator();

    const raw =
        \\{
        \\  "messages": [
        \\    {"role":"system","content":"You are helpful."},
        \\    {"role":"user","content":"Check weather"},
        \\    {"role":"assistant","reasoning_content":"check","tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Lyon\"}"}}]},
        \\    {"role":"tool","tool_call_id":"call_1","name":"weather","content":"20C"}
        \\  ]
        \\}
    ;
    const parsed = try std.json.parseFromSlice(openai.ChatRequest, ra, raw, .{ .ignore_unknown_fields = true });
    const msgs = try buildTekkenMessages(ra, parsed.value.messages, &.{});
    try std.testing.expectEqual(@as(usize, 4), msgs.len);
    try std.testing.expectEqualStrings("You are helpful.", msgs[0].content);
    try std.testing.expectEqualStrings("check", msgs[2].reasoning_content);
    try std.testing.expectEqual(@as(usize, 1), msgs[2].tool_calls.len);
    try std.testing.expectEqualStrings("call_1", msgs[2].tool_calls[0].id);
    try std.testing.expectEqualStrings("weather", msgs[2].tool_calls[0].name);
    try std.testing.expectEqualStrings("{\"city\":\"Lyon\"}", msgs[2].tool_calls[0].arguments);
    try std.testing.expectEqualStrings("call_1", msgs[3].tool_call_id);
    try std.testing.expectEqualStrings("20C", msgs[3].content);
}

test "stripTekkenTurnPrefix removes leading BOS and [MODEL_SETTINGS] block (#129)" {
    const with_settings = [_]u32{ 1, 36, 100, 101, 37, 3, 200, 4 };
    try std.testing.expectEqualSlices(u32, &.{ 3, 200, 4 }, stripTekkenTurnPrefix(&with_settings, 1, 36, 37));

    const bos_only = [_]u32{ 1, 3, 200, 4 };
    try std.testing.expectEqualSlices(u32, &.{ 3, 200, 4 }, stripTekkenTurnPrefix(&bos_only, 1, 36, 37));

    const plain_delta = [_]u32{ 3, 200, 4 };
    try std.testing.expectEqualSlices(u32, &.{ 3, 200, 4 }, stripTekkenTurnPrefix(&plain_delta, 1, 36, 37));
}

test "SamplerAdapter applies TekkenToolMask and computes top-k entropy (#130) & VQAScore token lookup (#131)" {
    const gpa = std.testing.allocator;
    // Minimal synthetic Tekken v15 JSON with special tokens + "Yes", "No", "read", "_file", "bash".
    const tekken_json =
        \\{
        \\  "config": {"default_num_special_tokens": 40, "default_vocab_size": 50},
        \\  "special_tokens": [
        \\    {"rank": 1, "token_str": "<s>"},
        \\    {"rank": 2, "token_str": "</s>"},
        \\    {"rank": 9, "token_str": "[TOOL_CALLS]"},
        \\    {"rank": 32, "token_str": "[ARGS]"},
        \\    {"rank": 33, "token_str": "[CALL_ID]"},
        \\    {"rank": 34, "token_str": "[THINK]"},
        \\    {"rank": 35, "token_str": "[/THINK]"}
        \\  ],
        \\  "vocab": [
        \\    {"rank": 0, "token_bytes": "WWVz"},
        \\    {"rank": 1, "token_bytes": "Tm8="},
        \\    {"rank": 2, "token_bytes": "cmVhZA=="},
        \\    {"rank": 3, "token_bytes": "X2ZpbGU="},
        \\    {"rank": 4, "token_bytes": "YmFzaA=="}
        \\  ]
        \\}
    ;
    var tok = try TekkenTokenizer.parseSlice(gpa, tekken_json);
    defer tok.deinit();

    // #131: Yes/No token resolution + VQAScore calibrated probability.
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const yes_id = resolveTekkenAnswerTokenId(&tok, arena.allocator(), "Yes", " Yes").?;
    const no_id = resolveTekkenAnswerTokenId(&tok, arena.allocator(), "No", " No").?;
    try std.testing.expectEqual(@as(u32, 40), yes_id);
    try std.testing.expectEqual(@as(u32, 41), no_id);
    try std.testing.expect(vision_http.calibrateYesProbability(4.5, 0.5) > 0.98);
    try std.testing.expect(vision_http.calibrateYesProbability(-2.5, 1.5) < 0.02);

    // #130: SamplerAdapter masks [TOOL_CALLS] under mode=none and computes finite top-k entropy.
    var samp: SamplerAdapter = .{
        .sampler = sampler_mod.Sampler.init(42),
        .params = .{ .temperature = 0.0 },
        .tok = &tok,
        .tool_mask = tool_mask_mod.TekkenToolMask.init(.none, &.{}, .{
            .tool_calls_id = tok.tool_calls_id,
            .call_id_tok = tok.call_id_tok,
            .args_id = tok.args_id,
            .think_open_id = tok.think_open_id,
            .think_close_id = tok.think_close_id,
            .eos_id = tok.eos_id,
        }, false),
        .compute_entropy = true,
    };
    const hook = samp.asHook();
    try std.testing.expect(hook.blocksTop1(tok.tool_calls_id, false));
    try std.testing.expect(!hook.blocksTop1(40, false));

    var logits: [50]f32 = @splat(-10.0);
    logits[tok.tool_calls_id] = 50.0; // blocked by tool_mode = none
    logits[40] = 3.0; // "Yes" -> best remaining
    logits[41] = 2.0; // "No" -> runner-up (non-zero entropy!)
    const out = hook.sample(&logits, 0, false);
    try std.testing.expectEqual(@as(u32, 40), out.token);
    try std.testing.expect(std.math.isFinite(out.entropy) and out.entropy > 0.1);
}
