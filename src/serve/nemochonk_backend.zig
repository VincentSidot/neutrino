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
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");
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
        .cancelActive = cancelActiveImpl,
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
            13_500;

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
            .vqa_score = false,
            .elastic_vram = true,
            .vram_arbiter = true,
            .sessions = false,
            .cache_control = false,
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
        var samp_holder: SamplerAdapter = .{
            .sampler = sampler_mod.Sampler.init(sampling_params.seed),
            .params = sampling_params,
        };
        const gen_req: nemochonk.serve_adapter.GenerateRequest = .{
            .max_tokens = req.opts.max_tokens,
            .eos_id = self.tok.eos_id,
            .is_greedy = sampling_params.isGreedy(),
            .sampler = if (sampling_params.isGreedy()) null else samp_holder.asHook(),
            .image_token_id = self.tok.image_token_id,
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

                const gen_res = self.runLockedGenerate(req.prompt_ids, raw_images, gen_req, driver.asTokenSink()) catch |err| {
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

                const gen_res = self.runLockedGenerate(req.prompt_ids, raw_images, gen_req, driver.asTokenSink()) catch |err| {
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
            .policy = .lru,
            .active_policy = .lru,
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

        if (raw_images.len > 0) {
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
            expanded_owned = expanded;
            if (expanded.len >= self.maxContext()) return error.ContextExceeded;
            eff_prompt = expanded;

            const flat_embeds = try self.gpa.alloc([nemochonk.engine.dim]f32, total_img_toks);
            embeds_owned = flat_embeds;
            var cursor: usize = 0;
            for (encoded) |img| {
                const nt: usize = img.nTokens();
                const src_rows: []const [nemochonk.engine.dim]f32 = @alignCast(std.mem.bytesAsSlice([nemochonk.engine.dim]f32, std.mem.sliceAsBytes(img.embd)));
                @memcpy(flat_embeds[cursor .. cursor + nt], src_rows[0..nt]);
                cursor += nt;
            }
            gen_req.vision_embeds = flat_embeds;
            gen_req.image_token_id = self.tok.image_token_id;
        }

        const res = try self.adapter.generate(eff_prompt, gen_req, sink);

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

    fn asHook(self: *SamplerAdapter) nemochonk.serve_adapter.SampleHook {
        return .{ .ctx = self, .sampleFn = sampleFn };
    }

    fn sampleFn(ctx: *anyopaque, logits: []const f32, pos: usize) u32 {
        const self: *SamplerAdapter = @ptrCast(@alignCast(ctx));
        return self.sampler.sampleAt(logits, self.params, pos);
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
