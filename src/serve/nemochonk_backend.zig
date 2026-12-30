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
const l3_cache = @import("l3_cache");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const nemochonk = @import("nemochonk");
const common = @import("common.zig");
const backend_drivers = @import("backend_drivers.zig");
const decode_policy = @import("decode_policy.zig");
const drivers = @import("nemochonk_drivers.zig");
const nc_vision = @import("nemochonk_vision.zig");
const mm_vision = @import("mm_vision.zig");
const scheduler = @import("scheduler.zig");
const vision_http = @import("vision_http.zig");
const metrics = @import("metrics.zig");
const progress = @import("progress.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");
const disk_cache = @import("disk_cache.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const llm_backend = @import("llm_backend.zig");
const sampling_presets = @import("sampling_presets.zig");

const Allocator = std.mem.Allocator;
const TekkenTokenizer = tokenizer.tekken.TekkenTokenizer;
const ServeAdapter = nemochonk.serve_adapter.ServeAdapter;
const SamplerAdapter = drivers.SamplerAdapter;
const LiveMetricsBridge = drivers.LiveMetricsBridge;
const ChatTokenDriver = drivers.ChatTokenDriver;
const CompletionTokenDriver = drivers.CompletionTokenDriver;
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
} || cuda.Error || tokenizer.tekken.Error || nemochonk.serve_adapter.Error;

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
    /// Card-wide VRAM ceiling in MiB (derived from card at startup in daemon/standalone mode, `#192`).
    vram_ceiling_mib: u64 = cuda.transfer.fallback_vram_ceiling_mib,
    /// Hard VRAM ceiling in MiB writable via `/v1/vram/policy` (`#192`).
    vram_max_mib: u64 = cuda.transfer.fallback_vram_max_mib,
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
    /// Optional daemon-scoped L3 `KeyRing` for streaming `Aegis256` encryption (`#160`).
    kv_key_ring: ?*l3_cache.KeyRing = null,
    /// Optional daemon-owned CUDA context to share instead of creating/destroying a private one (`#148`).
    external_context: ?cuda.Context = null,
    /// Optional daemon-owned `VramArbiter` shared across hot-swapped models & auxiliaries (`#148`).
    external_arbiter: ?*vram_arbiter.VramArbiter = null,
    /// Optional external DFlash-2 drafter checkpoint path (`#151`); when set, skips native `mtp_layers.0` + `lm_head_q4`.
    dflash_path: ?[]const u8 = null,
    /// GPU weight format for `dflash_path` (`.q4_0` ~510 MiB default, or `.q8_0` ~850 MiB).
    dflash_weight_format: nemochonk.dflash.WeightFormat = .q4_0,
    /// Explicitly skip loading native `mtp_layers.0` + `lm_head_q4` + `160` pinned MTP slabs (`~944+ MiB` VRAM saved).
    disable_native_mtp: bool = false,
    /// Optional load-time LoRA adapter path (PEFT dir or GGUF LoRA, `#153`).
    lora_path: ?[]const u8 = null,
    /// User LoRA scale multiplier (`0.0` = identity/no-op, `1.0` = nominal, `#153`).
    lora_scale: f32 = 1.0,
    /// LoRA application mode (`auto`, `loadtime`, or `runtime`, `#153`).
    lora_mode: weights.lora.ApplyMode = .auto,
    /// Optional directory holding quantized `blk.<LL>.g8i8.bin` (+ `blk.mtp.g8i8.bin`) layers (`2.0625 bpw`).
    g8i8_dir: ?[]const u8 = null,
    /// Optional per-model `.zon` preset sampling overrides (`#169`).
    sampling_presets: sampling_presets.PresetOverrides = .{},
    /// Optional byte-level weight-loading progress hook (`#188`).
    load_progress: ?cuda.transfer.ByteProgressHook = null,
};

/// Live serving backend wrapping `NemoChonkEngine` (`ServeAdapter`), `TekkenTokenizer`,
/// and `VramArbiter` for `neutrino-serve --nemochonk-dir <path>`.
pub const NemoChonkBackend = struct {
    base: backend_drivers.SingleSlotBase,
    tok: TekkenTokenizer,
    adapter: ServeAdapter,
    model_dir: []u8,
    has_vision: bool = false,
    pixtral_enc: ?vision.PixtralEncoder = null,
    vision_cache: mm_vision.VisionEmbdCache,
    cached_breakdown: VramBreakdown = .{},
    sampling_presets: sampling_presets.PresetOverrides = .{},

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
        .scoreVisionBatch = scoreVisionBatchImpl,
    };

    /// Initializes CUDA context, loads Tekken v15 tokenizer & NemoChonk engine,
    /// and wires `VramArbiter` hooks for auxiliary engines.
    pub fn init(gpa: Allocator, io: std.Io, opts: InitOptions) Error!*NemoChonkBackend {
        const acquired = try backend_drivers.acquireCudaContext(opts.external_context);
        var ctx = acquired.ctx;
        const owns_ctx = acquired.owns;
        errdefer if (owns_ctx) ctx.destroy() catch |err| log.warn("nemochonk ctx destroy failed: {t}", .{err});

        const tok_path = try std.Io.Dir.path.join(gpa, &.{ opts.model_dir, "tekken.json" });
        defer gpa.free(tok_path);

        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        var tok = try TekkenTokenizer.loadFile(gpa, io, tok_path);
        errdefer tok.deinit();

        const hot_budget: u32 = if (opts.hot_expert_budget_mib > 0)
            @intCast(@min(opts.hot_expert_budget_mib, std.math.maxInt(u32)))
        else
            65_535;

        const skip_native_mtp = opts.disable_native_mtp or (opts.dflash_path != null);
        var adapter = try ServeAdapter.init(gpa, io, opts.model_dir, .{
            .vram_ceiling_bytes = opts.vram_ceiling_mib * (1 << 20),
            .max_ctx = opts.max_ctx,
            .kv_mode = opts.kv_mode, // null = auto: F16 <= 64k, SealKV-Q4_1 > 64k (1M all-in-VRAM!)
            .hot_expert_budget_mib = hot_budget,
            // Reserve 896 MiB on top of hybrid_moe_swap's 640 MiB (1536 MiB total below
            // vram_ceiling) so long-prompt PrefillWorkspace + concurrent STT + cold TTS fit
            // during an active NemoChonk turn without stalling TTS on `engine_mu` (#192).
            .slab_extra_headroom_mib = 896,
            .cold_policy = opts.cold_policy,
            .cpu_threads = opts.cpu_threads,
            .enable_promotion = true,
            .max_promote_per_token = 280,
            .disable_native_mtp = skip_native_mtp,
            .tap_capture_enabled = opts.dflash_path != null,
            .dflash_path = opts.dflash_path,
            .dflash_weight_format = opts.dflash_weight_format,
            .mtp_pin_slabs = if (opts.g8i8_dir != null) 320 else 160,
            .g8i8_dir = opts.g8i8_dir,
            .lora_path = opts.lora_path,
            .lora_scale = opts.lora_scale,
            .lora_mode = opts.lora_mode,
            .load_progress = opts.load_progress,
        }, if (skip_native_mtp) 0 else opts.mtp_depth, opts.prefill_chunk);
        errdefer adapter.deinit();
        if (opts.kv_disk_dir) |kd| adapter.attachDiskCacheWithKeyRing(kd, opts.kv_disk_max_bytes, opts.kv_key_ring) catch |err| {
            log.warn("NemoChonk L3 NVMe disk cache disabled ({s}): {t}", .{ kd, err });
        };

        const dir_owned = try gpa.dupe(u8, opts.model_dir);
        errdefer gpa.free(dir_owned);

        const name_owned = try gpa.dupe(u8, opts.model_name orelse default_model_id);
        errdefer gpa.free(name_owned);

        const has_vision = vision.PixtralEncoder.hasPixtralWeights(gpa, io, opts.model_dir);

        const self = try gpa.create(NemoChonkBackend);
        errdefer gpa.destroy(self);

        self.* = .{
            .base = backend_drivers.SingleSlotBase.init(
                gpa,
                io,
                ctx,
                owns_ctx,
                name_owned,
                opts.vram_ceiling_mib,
                opts.vram_max_mib,
                opts.auto_vram,
                opts.external_arbiter,
            ),
            .tok = tok,
            .adapter = adapter,
            .model_dir = dir_owned,
            .has_vision = has_vision,
            .vision_cache = mm_vision.VisionEmbdCache.init(gpa, 128 << 20),
            .sampling_presets = opts.sampling_presets,
        };
        if (has_vision) self.base.registerEphemeralVision(256 << 20);
        self.refreshCachedStatsLocked();
        self.attachArbiterHooks();

        const t1 = std.Io.Clock.awake.now(io).nanoseconds;
        const vb = self.cached_breakdown;
        log.info(
            "NemoChonk ready in {d:.2}s | model={s} ctx={d} mtp={d} dflash={} vision={} | VRAM={d}/{d} MiB (dense={d} kv_dsa={d} hot_slabs={d} cold_mmap={d} MiB)",
            .{
                @as(f64, @floatFromInt(t1 - t0)) / 1e9,
                self.base.model_name,
                opts.max_ctx,
                self.adapter.mtp_depth,
                self.adapter.dflash != null,
                self.has_vision,
                self.base.cached_vram_used_mib,
                self.base.cached_vram_total_mib,
                vb.dense_mib,
                vb.kv_dsa_mib,
                vb.hot_slabs_mib,
                vb.cold_mmap_mib,
            },
        );
        return self;
    }

    /// Returns the active `VramArbiter` (daemon-shared if configured, else local).
    pub fn activeArbiter(self: *NemoChonkBackend) *vram_arbiter.VramArbiter {
        return self.base.activeArbiter();
    }

    /// Releases GPU buffers, tokenizer, CUDA context (when owned), and backend allocation.
    pub fn deinit(self: *NemoChonkBackend) void {
        self.base.detachArbiterHooks(true);
        self.base.context.setCurrent() catch |err| log.warn("nemochonk deinit setCurrent failed: {t}", .{err});
        self.vision_cache.deinit();
        if (self.pixtral_enc) |*pe| pe.deinit();
        self.adapter.deinit();
        self.tok.deinit();
        const gpa = self.base.gpa;
        gpa.free(self.model_dir);
        self.base.deinitResources("nemochonk");
        gpa.destroy(self);
    }

    /// Returns the unified polymorphic `LlmBackend` view for `serveHttp` (`#126`).
    pub fn asLlmBackend(self: *NemoChonkBackend) llm_backend.LlmBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn cast(ptr: *anyopaque) *NemoChonkBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn attachArbiterHooks(self: *NemoChonkBackend) void {
        self.base.attachMemInfoHook();
        const arb = self.activeArbiter();
        arb.setModelState(self.base.model_name, null);
        arb.setLlmFootprintHook(.{
            .ctx = self,
            .queryFn = llmFootprintHook,
        });
        arb.setElasticHook(.{
            .ctx = self,
            .currentMoeMib = currentMoeMibHook,
            .setMoeMib = setMoeMibHook,
            // Logical 256 MiB auto-VRAM quantum: NemoChonk's `resizeHotSlabs` reallocates the
            // unified slab pool, so tiny 3 MiB Hyprland VRAM wiggles must not trigger pool wipes.
            .slab_bytes = 256 << 20,
            .max_moe_mib = self.adapter.maxHotSlabsMib(),
            // Tell VramArbiter about NemoChonk's internal 1,536 MiB slab reserve (`slab_extra_headroom_mib + 640`)
            // so `tickAutoVram` never loops trying to grow past `computeSlabBudget`'s own cap (#210).
            .min_headroom_mib = self.adapter.slabHeadroomMib(),
            .hitRateFn = hitRateHook,
        });
    }

    fn llmFootprintHook(ctx: *anyopaque) vram_arbiter.LlmFootprint {
        const self = cast(ctx);
        self.base.stats_mu.lockUncancelable(self.base.io);
        defer self.base.stats_mu.unlock(self.base.io);
        return .{
            .dense_vram_mib = self.cached_breakdown.dense_mib,
            .moe_host_mib = self.cached_breakdown.cold_mmap_mib,
            .kv_vram_mib = self.cached_breakdown.kv_dsa_mib,
        };
    }

    fn currentMoeMibHook(ctx: *anyopaque) u64 {
        const self = cast(ctx);
        self.base.stats_mu.lockUncancelable(self.base.io);
        defer self.base.stats_mu.unlock(self.base.io);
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
            if (!self.base.engine_mu.tryLock()) return;
        } else {
            self.base.engine_mu.lockUncancelable(self.base.io);
        }
        defer self.base.engine_mu.unlock(self.base.io);
        self.base.context.setCurrent() catch |err| {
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
        self.base.stats_mu.lockUncancelable(self.base.io);
        defer self.base.stats_mu.unlock(self.base.io);
        return self.cached_breakdown.hot_hit_pct / 100.0;
    }

    fn refreshCachedStatsLocked(self: *NemoChonkBackend) void {
        const vb = self.adapter.vramBreakdown();
        const kv_used = self.adapter.cachedTokenCount();
        const mem = self.base.sampleCardMem("nemochonk");

        self.base.stats_mu.lockUncancelable(self.base.io);
        defer self.base.stats_mu.unlock(self.base.io);
        self.cached_breakdown = vb;
        self.base.cached_kv_used = kv_used;
        self.base.cached_vram_used_mib = mem.used_mib;
        self.base.cached_vram_total_mib = mem.total_mib;
    }

    /// Returns the advertised model identifier.
    pub fn modelName(self: *const NemoChonkBackend) []const u8 {
        return self.base.model_name;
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
        self.base.stats_mu.lockUncancelable(self.base.io);
        const vb = self.cached_breakdown;
        const kv_used = self.base.cached_kv_used;
        const used_mib = self.base.cached_vram_used_mib;
        const total_mib = self.base.cached_vram_total_mib;
        const dec_tps = self.base.last_decode_tps;
        const pre_tps = self.base.last_prefill_tps;
        self.base.stats_mu.unlock(self.base.io);

        const resident_pct: f64 = if (vb.total_experts > 0)
            @as(f64, @floatFromInt(vb.hot_slabs)) * 100.0 / @as(f64, @floatFromInt(vb.total_experts))
        else
            0.0;

        const bounds = self.activeArbiter().livePolicyBounds();
        return .{
            .max_ctx = self.adapter.eng.cfg.max_ctx,
            .prefill_rows = self.adapter.prefill_chunk,
            .vram_used_mib = used_mib,
            .vram_total_mib = total_mib,
            .active_slots = self.base.active_requests.load(.acquire),
            .max_slots = 1,
            .queued_requests = self.base.queued_requests.load(.acquire),
            .kv_used_tokens = kv_used,
            .kv_total_tokens = self.adapter.eng.cfg.max_ctx,
            .shared_prefix_pages = 0,
            .aggregate_decode_tps = dec_tps,
            .aggregate_prefill_tps = pre_tps,
            .elastic_enabled = true,
            .auto_vram = bounds.auto_vram,
            .vram_ceiling_mib = bounds.ceiling_mib,
            .moe_vram_mib = vb.hot_slabs_mib,
            .moe_host_mib = vb.cold_mmap_mib,
            .kv_vram_mib = vb.kv_dsa_mib,
            .kv_host_mib = 0,
            .moe_resident_pct = resident_pct,
            .moe_hit_rate = vb.hot_hit_pct / 100.0,
            .moe_policy = .wtinylfu,
            .vision_enabled = self.has_vision,
            .aux = self.activeArbiter().snapshot(),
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
        const defaults = sampling_presets.FamilyDefaults.nemochonk;
        return .{
            .model_name = self.base.model_name,
            .max_ctx = self.maxContext(),
            .mtp_depth = self.adapter.mtp_depth,
            .prefill_chunk = self.adapter.prefill_chunk,
            .default_chat_sampling = defaults.thinking,
            .default_chat_sampling_off = defaults.non_thinking,
            .sampling_presets = self.sampling_presets,
            .default_completion_sampling = .{ .temperature = 0.0, .top_p = 0.95, .top_k = 0, .min_p = 0.005, .seed = 0 },
            .random_seed_when_omitted = true,
        };
    }

    fn capabilitiesImpl(ptr: *anyopaque) llm_backend.Capabilities {
        const self = cast(ptr);
        return .{
            .vision = self.has_vision,
            .vqa_score = self.has_vision,
            .vqa_score_batch = self.has_vision,
            .elastic_vram = true,
            .vram_arbiter = true,
            .sessions = true,
            .cache_control = true,
            .concurrent_http = true,
            .native_tool_calls = true,
            .max_slots = 1,
            .cancel_by_request_id = true,
            .judge = true,
            .latent_steps = true,
            .json_schema = true,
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
        }) catch |err| switch (err) {
            error.ImageCountMismatch => return error.TokenizeFailed,
            else => |e| return e,
        };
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
        const policy = decode_policy.DecodePolicy.initTekken(req.opts, &self.tok);
        const need_hook = !sampling_params.isGreedy() or req.opts.include_entropy or policy.isConstrained();
        var samp_holder: SamplerAdapter = .{
            .policy = policy,
            .tok = &self.tok,
        };
        var live_bridge: LiveMetricsBridge = if (req.live_metrics) |ms| .{ .ms = ms, .io = self.base.io } else .{ .ms = null, .io = self.base.io };
        const gen_req: nemochonk.serve_adapter.GenerateRequest = .{
            .max_tokens = req.opts.max_tokens,
            .eos_id = self.tok.eos_id,
            .is_greedy = sampling_params.isGreedy(),
            .sampler = if (need_hook) samp_holder.asHook() else null,
            .image_token_id = self.tok.image_token_id,
            .thinking_budget_tokens = req.opts.thinking_budget_tokens,
            .think_open_id = self.tok.think_open_id,
            .think_close_id = self.tok.think_close_id,
            .tool_calls_id = self.tok.tool_calls_id,
            .include_entropy = req.opts.include_entropy,
            .cache_namespace_hash = req.opts.cache_namespace_hash,
            .cache_ephemeral = req.opts.cache_policy == .ephemeral,
            .cache_pinned = req.opts.cache_policy == .pin,
            .no_disk_cache = req.opts.no_disk_cache,
            .kv_key_id = req.opts.kv_key_id,
            .progress = if (req.progress) |rp| rp.asDflashHook() else if (req.live_metrics != null) live_bridge.asHook() else null,
            .latent = .{ .steps = req.opts.latent_steps, .top_k = req.opts.latent_top_k, .temp = req.opts.latent_temp, .min_entropy = req.opts.latent_min_entropy, .stop_prob = req.opts.latent_stop_prob },
            .probe_logit_ids3 = req.opts.probe_logit_ids3,
            .cancel_flag = req.opts.cancel_flag,
            .draft_temperature = sampling_params.temperature,
            .draft_seed = sampling_params.seed,
        };

        switch (req.kind) {
            .chat => {
                var driver: ChatTokenDriver = .{
                    .gpa = self.base.gpa,
                    .tok = &self.tok,
                    .sink = sink,
                    .parser = tokenizer.tekken.StreamParser.init(self.base.gpa),
                    .stop_matcher = common.StopMatcher.init(req.opts.stop_sequences),
                    .loop_det = @import("loop_detector.zig").LoopDetector.init(req.opts.loop_detection),
                    .samp = if (need_hook) &samp_holder else null,
                };
                defer driver.deinit();

                const gen_res = self.runLockedGenerate(req.prompt_ids, raw_images, req.session_id, gen_req, driver.asTokenSink(), req.progress) catch |err| {
                    return mapAdapterError(err);
                };
                driver.finish() catch |err| return mapStreamError(err);
                const cancelled = if (req.opts.cancel_flag) |cf| cf.load(.acquire) else false;
                const budget_hit = if (req.opts.thinking_budget_tokens) |b| b > 0 and driver.parser.thinking_tokens >= b else false;
                return toCommonStats(gen_res, driver.parser.thinking_tokens, driver.loop_hit, driver.stop_matcher.matched, cancelled, budget_hit);
            },
            .completion => {
                var driver: CompletionTokenDriver = .{
                    .gpa = self.base.gpa,
                    .tok = &self.tok,
                    .sink = sink,
                    .stop_matcher = common.StopMatcher.init(req.opts.stop_sequences),
                    .loop_det = @import("loop_detector.zig").LoopDetector.init(req.opts.loop_detection),
                    .samp = if (need_hook) &samp_holder else null,
                };
                defer driver.deinit();

                const gen_res = self.runLockedGenerate(req.prompt_ids, raw_images, req.session_id, gen_req, driver.asTokenSink(), req.progress) catch |err| {
                    return mapAdapterError(err);
                };
                driver.finish() catch |err| return mapStreamError(err);
                const cancelled = if (req.opts.cancel_flag) |cf| cf.load(.acquire) else false;
                return toCommonStats(gen_res, 0, driver.loop_hit, driver.stop_matcher.matched, cancelled, false);
            },
        }
    }

    fn arbiterImpl(ptr: *anyopaque) ?*vram_arbiter.VramArbiter {
        return cast(ptr).activeArbiter();
    }

    fn vramStatusImpl(ptr: *anyopaque) ?vram_arbiter.StatusSnapshot {
        return cast(ptr).activeArbiter().statusSnapshot();
    }

    fn elasticStatusImpl(ptr: *anyopaque) ?llm_backend.ElasticStatus {
        const self = cast(ptr);
        const t = self.telemetry();
        const vb = t.vram_breakdown orelse metrics.VramBreakdown{};
        self.base.stats_mu.lockUncancelable(self.base.io);
        const hot_slabs = self.cached_breakdown.hot_slabs;
        const total_experts = self.cached_breakdown.total_experts;
        self.base.stats_mu.unlock(self.base.io);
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
        const t0 = std.Io.Clock.awake.now(self.base.io).nanoseconds;
        const arb = self.activeArbiter();
        if (req.vram_ceiling_mib != null or req.auto_vram != null) {
            arb.setBounds(req.vram_ceiling_mib, null, null, null, req.auto_vram);
            const live = arb.livePolicyBounds();
            self.base.vram_ceiling_mib = live.ceiling_mib;
            self.base.auto_vram = live.auto_vram;
            self.adapter.eng.cfg.vram_ceiling_bytes = live.ceiling_mib << 20;
        }
        const target_moe = llm_backend.resolveTargetMoeMib(req, self.adapter.maxHotSlabsMib());
        if (target_moe) |m| {
            setMoeMibHook(self, m, true);
        }
        const t1 = std.Io.Clock.awake.now(self.base.io).nanoseconds;
        const t = self.telemetry();
        const vb = t.vram_breakdown orelse metrics.VramBreakdown{};
        self.base.stats_mu.lockUncancelable(self.base.io);
        const slabs = self.cached_breakdown.hot_slabs;
        self.base.stats_mu.unlock(self.base.io);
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
        const st = self.base.applyVramPolicy(upd);
        if (upd.ceiling_mib != null) {
            self.adapter.eng.cfg.vram_ceiling_bytes = self.base.liveCeilingMib() << 20;
        }
        return st;
    }

    fn applyVramWorkflowsImpl(ptr: *anyopaque, upd: llm_backend.VramWorkflowsUpdate) ?vram_arbiter.StatusSnapshot {
        return cast(ptr).base.applyVramWorkflows(upd);
    }

    fn wantsWatchdogImpl(_: *anyopaque, _: bool) bool {
        return true;
    }

    fn tickAutoVramImpl(ptr: *anyopaque, now_ms: i64) void {
        const self = cast(ptr);
        const arb = self.activeArbiter();
        if (!self.base.auto_vram and !arb.auto_vram_enabled) return;
        _ = arb.tickAutoVram(now_ms);
    }

    fn cancelActiveImpl(ptr: *anyopaque) bool {
        return cast(ptr).base.cancelActive();
    }

    /// Handles `/v1/sessions*` (list/create/fork/merge/delete) and `/v1/cache*` control RPCs (`#129`).
    fn runControlImpl(ptr: *anyopaque, op: hub_mod.ControlOp) hub_mod.ControlResult {
        const self = cast(ptr);
        return switch (op) {
            .list_sessions => blk: {
                self.base.engine_mu.lockUncancelable(self.base.io);
                defer self.base.engine_mu.unlock(self.base.io);
                var count: usize = 0;
                for (self.adapter.store.entries.items) |*e| {
                    if (e.explicit) count += 1;
                }
                const list = self.base.gpa.alloc(scheduler.SessionInfo, count) catch break :blk .{ .err = error.OutOfMemory };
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
                    const est_bytes = nc_vision.estimateMissingVramBytes(self.base.gpa, &self.vision_cache, cs.raw_images);
                    if (est_bytes > 0) {
                        const lease = self.activeArbiter().acquire(.vision, est_bytes, self.base.nowMs());
                        if (!lease.granted) break :blk .{ .err = error.VramLimitExceeded };
                        vis_lease = lease;
                    }
                }
                defer if (vis_lease) |lease| self.activeArbiter().release(lease, false, self.base.nowMs());

                self.base.engine_mu.lockUncancelable(self.base.io);
                defer {
                    self.refreshCachedStatsLocked();
                    self.base.engine_mu.unlock(self.base.io);
                }
                self.base.context.setCurrent() catch break :blk .{ .err = error.CallbackFailed };

                var eff_prompt: []const u32 = cs.tokens;
                var prep_owned: ?nc_vision.ExpandedVision = null;
                defer if (prep_owned) |*p| p.deinit(self.base.gpa);

                if (cs.raw_images.len > 0) {
                    const prep = nc_vision.encodeAndExpandImages(
                        self.base.gpa,
                        self.base.io,
                        &self.pixtral_enc,
                        &self.vision_cache,
                        self.model_dir,
                        self.base.liveCeilingMib(),
                        &self.tok,
                        self.maxContext(),
                        self.adapter.eng.stream,
                        cs.tokens,
                        cs.raw_images,
                    ) catch |err| {
                        break :blk .{ .err = mapSessionError(err) };
                    };
                    prep_owned = prep;
                    eff_prompt = prep.expanded;
                }

                const sid = self.adapter.createSessionWithPrivacy(
                    eff_prompt,
                    if (prep_owned) |p| p.embeds else null,
                    self.tok.image_token_id,
                    cs.no_disk_cache,
                    cs.kv_key_id,
                ) catch |err| {
                    break :blk .{ .err = mapSessionError(err) };
                };
                const entry = self.adapter.store.findExplicit(sid) orelse break :blk .{ .err = error.SessionNotFound };
                break :blk .{ .created = self.buildSessionInfoLocked(entry) };
            },
            .fork_session => |sid| blk: {
                const t0 = std.Io.Clock.awake.now(self.base.io).nanoseconds;
                self.base.engine_mu.lockUncancelable(self.base.io);
                defer self.base.engine_mu.unlock(self.base.io);
                const child_id = self.adapter.forkSession(sid) catch |err| {
                    break :blk .{ .err = switch (err) {
                        error.SessionNotFound => error.SessionNotFound,
                        else => error.OutOfMemory,
                    } };
                };
                const child = self.adapter.store.findExplicit(child_id) orelse break :blk .{ .err = error.SessionNotFound };
                const info = self.buildSessionInfoLocked(child);
                const t1 = std.Io.Clock.awake.now(self.base.io).nanoseconds;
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
                const t0 = std.Io.Clock.awake.now(self.base.io).nanoseconds;
                self.base.engine_mu.lockUncancelable(self.base.io);
                defer {
                    self.refreshCachedStatsLocked();
                    self.base.engine_mu.unlock(self.base.io);
                }
                self.base.context.setCurrent() catch break :blk .{ .err = error.CallbackFailed };
                const mr = self.adapter.mergeSessions(m.ids, m.sep) catch |err| {
                    break :blk .{ .err = mapSessionError(err) };
                };
                const t1 = std.Io.Clock.awake.now(self.base.io).nanoseconds;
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
                self.base.engine_mu.lockUncancelable(self.base.io);
                defer self.base.engine_mu.unlock(self.base.io);
                self.adapter.deleteSession(sid) catch break :blk .{ .err = error.SessionNotFound };
                break :blk .deleted;
            },
            .get_cache_stats => blk: {
                self.base.engine_mu.lockUncancelable(self.base.io);
                defer self.base.engine_mu.unlock(self.base.io);
                const st = self.adapter.store.stats();
                break :blk .{ .cache_stats = .{
                    .radix = .{
                        .cached_pages = @intCast((st.total_tokens + 63) / 64),
                        .pinned_pages = @intCast((st.pinned_tokens + 63) / 64),
                        .checkpoints = st.total_entries,
                        .checkpoint_bytes = st.unique_bytes,
                        .max_checkpoint_bytes = st.max_host_bytes,
                    },
                    .disk = if (self.adapter.disk_cache) |dc| dc.stats() else .{},
                } };
            },
            .evict_cache_namespace => |ns_hash| blk: {
                self.base.engine_mu.lockUncancelable(self.base.io);
                defer self.base.engine_mu.unlock(self.base.io);
                self.base.context.setCurrent() catch |err| log.warn("nemochonk evict_cache_namespace setCurrent failed: {t}", .{err});
                const ev = self.adapter.evictNamespace(ns_hash);
                const disk_freed: u64 = if (self.adapter.disk_cache) |dc| dc.evictNamespace(ns_hash) else 0;
                self.refreshCachedStatsLocked();
                break :blk .{ .cache_evicted = .{
                    .ram_pages_freed = @intCast((ev.tokens_freed + 63) / 64),
                    .ram_checkpoints_freed = ev.entries_freed,
                    .ram_bytes_freed = ev.bytes_freed,
                    .disk_bytes_freed = disk_freed,
                } };
            },
            .pin_cache_namespace => |p| blk: {
                self.base.engine_mu.lockUncancelable(self.base.io);
                defer self.base.engine_mu.unlock(self.base.io);
                var upd = self.adapter.store.pinNamespace(p.ns_hash, p.pinned);
                if (p.ns_hash != 0) {
                    if (self.adapter.has_prompt_ckpt and self.adapter.ckpt_namespace_hash == p.ns_hash) {
                        self.adapter.ckpt_pinned = p.pinned;
                        upd += 1;
                    }
                    if (self.adapter.cached_tokens.items.len > 0 and self.adapter.live_namespace_hash == p.ns_hash) {
                        self.adapter.live_pinned = p.pinned;
                        upd += 1;
                        if (p.pinned and !self.adapter.live_ephemeral and !self.adapter.store.contains(self.adapter.cached_tokens.items, self.adapter.cached_vision_hash)) {
                            if (self.base.context.setCurrent()) {
                                nemochonk.serve_adapter.serve_prefix.archiveLiveBranchRam(&self.adapter) catch |err| {
                                    log.warn("pin_cache_namespace archiveLiveBranchRam failed: {t}", .{err});
                                };
                            } else |err| {
                                log.warn("pin_cache_namespace setCurrent failed: {t}", .{err});
                            }
                        }
                    }
                }
                const disk_upd: u32 = if (self.adapter.disk_cache) |dc| dc.pinNamespace(p.ns_hash, p.pinned) else 0;
                break :blk .{ .cache_pinned = .{ .ram_nodes_updated = upd, .disk_blocks_updated = disk_upd } };
            },
            .unlock_cache_key => |kid_hash| blk: {
                self.base.engine_mu.lockUncancelable(self.base.io);
                defer self.base.engine_mu.unlock(self.base.io);
                const unlocked: u32 = if (self.adapter.disk_cache) |dc| (dc.unlockKey(kid_hash) catch 0) else 0;
                break :blk .{ .cache_key_unlocked = unlocked };
            },
            .lock_cache_key => |kid_hash| blk: {
                self.base.engine_mu.lockUncancelable(self.base.io);
                defer self.base.engine_mu.unlock(self.base.io);
                const dropped: u32 = if (self.adapter.disk_cache) |dc| dc.lockKey(kid_hash) else 0;
                break :blk .{ .cache_key_locked = dropped };
            },
            else => .none,
        };
    }

    fn scoreVisionImpl(
        ptr: *anyopaque,
        ra: Allocator,
        image: *const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []llm_backend.VisionClauseScore,
    ) common.Error!void {
        const one = [_]vision.RgbImage{image.*};
        return scoreVisionBatchImpl(ptr, ra, &one, clauses, out_scores);
    }

    /// Multi-image 1-pass Pixtral `VQAScore` (`#131`, `#144`): acquires ONE `.vision`
    /// `VramArbiter` lease and delegates to `nemochonk_vision.scoreBatchLocked`.
    fn scoreVisionBatchImpl(
        ptr: *anyopaque,
        ra: Allocator,
        images: []const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []llm_backend.VisionClauseScore,
    ) common.Error!void {
        const self = cast(ptr);
        if (!self.has_vision) return error.CallbackFailed;
        if (images.len == 0 or clauses.len == 0 or out_scores.len < images.len * clauses.len) return error.EmptyPrompt;

        const yes_id = nc_vision.resolveAnswerTokenId(&self.tok, ra, "Yes", " Yes") orelse return error.CallbackFailed;
        const no_id = nc_vision.resolveAnswerTokenId(&self.tok, ra, "No", " No") orelse return error.CallbackFailed;

        const est_bytes = nc_vision.estimateMissingVramBytes(self.base.gpa, &self.vision_cache, images);
        var vis_lease: ?vram_arbiter.Lease = null;
        if (est_bytes > 0) {
            const lease = self.activeArbiter().acquire(.vision, est_bytes, self.base.nowMs());
            if (!lease.granted) return error.VramLimitExceeded;
            vis_lease = lease;
        }
        defer if (vis_lease) |l| self.activeArbiter().release(l, false, self.base.nowMs());

        _ = self.base.queued_requests.fetchAdd(1, .acq_rel);
        self.base.engine_mu.lockUncancelable(self.base.io);
        _ = self.base.queued_requests.fetchSub(1, .acq_rel);
        _ = self.base.active_requests.fetchAdd(1, .acq_rel);
        defer {
            self.refreshCachedStatsLocked();
            _ = self.base.active_requests.fetchSub(1, .acq_rel);
            self.base.engine_mu.unlock(self.base.io);
        }

        self.base.context.setCurrent() catch |err| return if (cuda.toPoisonError(err)) |pe| pe else error.CallbackFailed;
        return nc_vision.scoreBatchLocked(
            self.base.gpa,
            self.base.io,
            ra,
            &self.pixtral_enc,
            &self.vision_cache,
            self.model_dir,
            self.base.liveCeilingMib(),
            &self.tok,
            &self.adapter,
            images,
            clauses,
            yes_id,
            no_id,
            out_scores,
        );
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

    fn runLockedGenerate(
        self: *NemoChonkBackend,
        prompt_ids: []const u32,
        raw_images: []const vision.RgbImage,
        session_id: ?scheduler.SessionId,
        gen_req_in: nemochonk.serve_adapter.GenerateRequest,
        sink: nemochonk.serve_adapter.TokenSink,
        req_prog: ?*progress.RequestProgress,
    ) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.GenerateResult {
        // Acquire ephemeral VramArbiter lease for Pixtral Vision BEFORE locking `engine_mu`
        // only when at least one image misses the host-RAM `vision_cache` (`#193`).
        var vis_lease: ?vram_arbiter.Lease = null;
        if (raw_images.len > 0) {
            const est_bytes = nc_vision.estimateMissingVramBytes(self.base.gpa, &self.vision_cache, raw_images);
            if (est_bytes > 0) {
                const room_hook = if (req_prog) |rp| rp.asRoomHook() else null;
                const lease = self.activeArbiter().acquireWithRoom(.vision, est_bytes, self.base.nowMs(), room_hook);
                if (!lease.granted) return error.VramLimitExceeded;
                vis_lease = lease;
            }
        }
        defer if (vis_lease) |lease| {
            self.activeArbiter().release(lease, false, self.base.nowMs());
        };

        if (gen_req_in.cancel_flag) |cf| if (cf.load(.acquire)) return .{ .prompt_tokens = @intCast(prompt_ids.len) };
        if (!self.base.acquireEngineSlot(req_prog, gen_req_in.cancel_flag)) {
            return .{ .prompt_tokens = @intCast(prompt_ids.len) };
        }
        defer {
            self.refreshCachedStatsLocked();
            self.base.releaseEngineSlot();
        }
        if (gen_req_in.cancel_flag) |cf| if (cf.load(.acquire)) return .{ .prompt_tokens = @intCast(prompt_ids.len) };
        try self.base.context.setCurrent();
        self.base.cancel_requested.store(false, .release);
        var gen_req = gen_req_in;
        if (gen_req.cancel_flag == null) gen_req.cancel_flag = &self.base.cancel_requested;
        var eff_prompt: []const u32 = prompt_ids;
        var prep_owned: ?nc_vision.ExpandedVision = null;
        defer if (prep_owned) |*p| p.deinit(self.base.gpa);
        var session_combined: ?[]u32 = null;
        defer if (session_combined) |buf| self.base.gpa.free(buf);

        if (raw_images.len > 0) {
            const vis_prog: ?vision.VisionProgressHook = if (req_prog) |rp| .{
                .ctx = rp,
                .onProgressFn = rp.asVisionHook().onProgressFn,
            } else null;
            const prep = try nc_vision.encodeAndExpandImagesWithProgress(
                self.base.gpa,
                self.base.io,
                &self.pixtral_enc,
                &self.vision_cache,
                self.model_dir,
                self.base.liveCeilingMib(),
                &self.tok,
                self.maxContext(),
                self.adapter.eng.stream,
                prompt_ids,
                raw_images,
                vis_prog,
            );
            prep_owned = prep;
            eff_prompt = prep.expanded;
            gen_req.vision_embeds = prep.embeds;
            gen_req.vision_image_counts = prep.image_counts;
            gen_req.image_token_id = self.tok.image_token_id;
            gen_req.image_break_token_id = self.tok.image_break_token_id;
            gen_req.image_end_token_id = self.tok.image_end_token_id;
        }

        if (session_id) |sid| {
            const sess = self.adapter.store.findExplicit(sid) orelse return error.SessionNotFound;
            const already_full = eff_prompt.len > sess.tokens.len and
                std.mem.eql(u32, eff_prompt[0..sess.tokens.len], sess.tokens);
            if (!already_full) {
                const delta = stripTekkenTurnPrefix(eff_prompt, self.tok.bos_id, self.tok.settings_open_id, self.tok.settings_close_id);
                if (delta.len == 0) return error.EmptyPrompt;
                if (sess.tokens.len + delta.len >= self.maxContext()) return error.ContextExceeded;
                const combined = try self.base.gpa.alloc(u32, sess.tokens.len + delta.len);
                session_combined = combined;
                @memcpy(combined[0..sess.tokens.len], sess.tokens);
                @memcpy(combined[sess.tokens.len..], delta);
                eff_prompt = combined;
            }
        }

        const shared_len = nemochonk.serve_adapter.findTekkenSharedPrefixLen(eff_prompt, .{
            .bos_id = self.tok.bos_id,
            .settings_open_id = self.tok.settings_open_id,
            .settings_close_id = self.tok.settings_close_id,
            .sys_open_id = self.tok.sys_open_id,
            .sys_close_id = self.tok.sys_close_id,
            .tools_open_id = self.tok.tools_open_id,
            .tools_close_id = self.tok.tools_close_id,
            .inst_open_id = self.tok.inst_open_id,
        });
        gen_req.shared_prefix_len = @intCast(@min(shared_len, std.math.maxInt(u32)));

        const res = try self.adapter.generate(eff_prompt, gen_req, sink);
        if (session_id) |sid| {
            try self.adapter.snapshotLiveIntoSession(sid);
        }

        self.base.recordTps(res.tok_per_sec, res.prompt_per_second, true);

        return res;
    }
};

fn mapAdapterError(err: nemochonk.serve_adapter.Error) common.Error {
    if (cuda.toPoisonError(err)) |pe| return pe;
    return switch (err) {
        error.ContextFull, error.ContextExceeded => error.ContextExceeded,
        error.EmptyPrompt => error.EmptyPrompt,
        error.ImageCountMismatch => error.ImageCountMismatch,
        error.OutOfMemory => error.OutOfMemory,
        error.VramLimitExceeded => error.VramLimitExceeded,
        else => error.CallbackFailed,
    };
}

fn mapStreamError(err: anyerror) common.Error {
    if (cuda.toPoisonError(err)) |pe| return pe;
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.VramLimitExceeded => error.VramLimitExceeded,
        else => error.CallbackFailed,
    };
}

fn mapSessionError(err: nemochonk.serve_adapter.Error) scheduler.Error {
    if (cuda.toPoisonError(err)) |pe| return pe;
    return switch (err) {
        error.SessionNotFound => error.SessionNotFound,
        error.EmptyMerge => error.EmptyMerge,
        error.EmptyPrompt => error.EmptyPrompt,
        error.ImageCountMismatch => error.ImageCountMismatch,
        error.ContextFull, error.ContextExceeded => error.ContextExceeded,
        error.OutOfMemory => error.OutOfMemory,
        error.VramLimitExceeded => error.VramLimitExceeded,
        else => error.CallbackFailed,
    };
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

fn toCommonStats(
    r: nemochonk.serve_adapter.GenerateResult,
    thinking_tokens: u32,
    loop_hit: ?common.LoopMetrics,
    stopped_by_seq: bool,
    cancelled: bool,
    thinking_budget_hit: bool,
) common.GenerateStats {
    const is_length = r.hit_length or loop_hit != null;
    const stop_reason = backend_drivers.resolveStopReason(loop_hit, cancelled, stopped_by_seq, r.hit_length);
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
        .finish_reason = if (is_length) .length else .stop,
        .stop_reason = stop_reason,
        .thinking_budget_hit = thinking_budget_hit,
        .loop_metrics = loop_hit,
        .first_step_entropy = r.first_step_entropy,
        .mean_entropy = r.mean_entropy,
        .latent_steps_used = r.latent_steps_used,
        .probe_logits3 = r.probe_logits3,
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
                    const args_str = try backend_drivers.stringifyToolCallArgs(ra, c.function.arguments);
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
    const yes_id = nc_vision.resolveAnswerTokenId(&tok, arena.allocator(), "Yes", " Yes").?;
    const no_id = nc_vision.resolveAnswerTokenId(&tok, arena.allocator(), "No", " No").?;
    try std.testing.expectEqual(@as(u32, 40), yes_id);
    try std.testing.expectEqual(@as(u32, 41), no_id);
    try std.testing.expect(vision_http.calibrateYesProbability(4.5, 0.5) > 0.98);
    try std.testing.expect(vision_http.calibrateYesProbability(-2.5, 1.5) < 0.02);

    // #130: SamplerAdapter masks [TOOL_CALLS] under mode=none and computes finite top-k entropy.
    var samp: SamplerAdapter = .{
        .policy = decode_policy.DecodePolicy.initTekken(.{
            .sampling = .{ .temperature = 0.0, .seed = 42 },
            .tool_mode = .none,
            .reasoning_effort = .off,
            .include_entropy = true,
        }, &tok),
        .tok = &tok,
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
