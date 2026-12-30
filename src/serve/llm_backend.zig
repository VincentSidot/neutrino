//! Thin host-side `LlmBackend` vtable interface unifying HTTP/SSE, `VramArbiter`,
//! `Sampler`, multimodal vision prefill, prefix caching, and metrics across all
//! served LLM architectures (Qwen4 solo/multi-client, NemoChonk-95B, and future
//! models, `#126`).
//!
//! All vtable calls occur at request / prefill / control-plane boundaries (`< 1 us`
//! overhead, zero GPU hot-path cost). Adding a new LLM backend requires `<= 200`
//! lines of adapter code without touching OpenAI JSON parsing, SSE framing,
//! metrics, or `/v1/vram/*` control endpoints.

const std = @import("std");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const spec_mod = @import("spec.zig");
const common = @import("common.zig");
const sampler = @import("sampler.zig");
const sampling_presets = @import("sampling_presets.zig");
const tool_call = @import("tool_call.zig");
const elastic_moe = @import("elastic_moe.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const metrics = @import("metrics.zig");
const progress = @import("progress.zig");
const openai = @import("openai.zig");
const scheduler = @import("scheduler.zig");
const session = @import("session.zig");
const hub_mod = @import("hub.zig");

const Allocator = std.mem.Allocator;

/// Static and default-sampling metadata exposed by an `LlmBackend`.
pub const ModelInfo = struct {
    /// Advertised OpenAI model ID (`/v1/models`, responses, `/health`, `/v1/metrics`).
    model_name: []const u8,
    /// Maximum context length in tokens.
    max_ctx: u32,
    /// Active native speculative MTP depth (`0` = disabled).
    mtp_depth: u32 = 0,
    /// Maximum prefill batch chunk size.
    prefill_chunk: u32 = 0,
    /// Default sampling parameters for thinking `/v1/chat/completions` when fields are omitted (`#169`).
    default_chat_sampling: sampler.Params = sampling_presets.FamilyDefaults.other.thinking,
    /// Default sampling parameters for non-thinking (`reasoning_effort == .off`) `/v1/chat/completions` (`#169`).
    default_chat_sampling_off: sampler.Params = sampling_presets.FamilyDefaults.other.non_thinking,
    /// Optional per-model `.zon` preset sampling overrides layered above model-family defaults (`#169`).
    sampling_presets: sampling_presets.PresetOverrides = .{},
    /// Optional per-model default `reasoning_effort` (set by daemon `ModelPreset` on hot-swap).
    default_reasoning_effort: ?tokenizer.ReasoningEffort = null,
    /// Default sampling parameters for `/v1/completions` when fields are omitted.
    default_completion_sampling: sampler.Params = .{
        .temperature = 0.0,
        .top_p = 0.95,
        .top_k = 40,
        .min_p = 0.0,
        .seed = 0,
    },
    /// When `true`, an omitted `seed` draws a fresh wall-clock seed per request.
    random_seed_when_omitted: bool = false,

    /// Returns this model's Level-3 built-in thinking / non-thinking chat sampling defaults (`#169`).
    pub fn chatSamplingDefaults(self: ModelInfo) sampling_presets.FamilyDefaults {
        return .{
            .thinking = self.default_chat_sampling,
            .non_thinking = self.default_chat_sampling_off,
        };
    }
};

/// Feature flags advertised by an `LlmBackend` to HTTP routers and `/v1/capabilities`.
pub const Capabilities = struct {
    /// Multimodal `image_url` input supported (Qwen4 Vision, NemoChonk Pixtral `#128`).
    vision: bool = false,
    /// Single-pass `POST /v1/vision/score` (`VQAScore`, `#113`) supported.
    vqa_score: bool = false,
    /// Dynamic elastic MoE VRAM slab resizing (`/v1/vram/budget`) supported.
    elastic_vram: bool = false,
    /// Unified `VramArbiter v2` status/policy/workflows (`/v1/vram/*`) supported.
    vram_arbiter: bool = false,
    /// Persistent CoW branchable sessions (`/v1/sessions*`) supported.
    sessions: bool = false,
    /// Namespace prefix cache inspection/pinning/eviction (`/v1/cache*`) supported.
    cache_control: bool = false,
    /// True when the backend supports concurrent HTTP worker threads & keep-alive.
    concurrent_http: bool = false,
    /// True when the backend natively emits parsed `tool_call.ToolCall` events
    /// through `StreamSink.onToolCall` (e.g. Tekken v15 `[TOOL_CALLS]`).
    /// When `false`, `chat_http` applies the Qwen XML `<tool_call>` stream parser.
    native_tool_calls: bool = false,
    /// Real concurrent slot capacity (`1` for NemoChonk / solo, `max_slots` for Qwen4 multi-client, `#141`).
    max_slots: u32 = 1,
    /// True when `POST /v1/cancel {"request_id":"..."}` cancels only the targeted request (`#141`).
    cancel_by_request_id: bool = false,
    /// True when `POST /v1/judge` stateless 1-pass calibrated decision judge is available (`#141`).
    judge: bool = false,
    /// True when training-free LaTER (`latent_steps`) is supported (`#99`, `#133`).
    latent_steps: bool = false,
    /// True when sampler-level `response_format: { type: "json_schema" }` is enforced (`#143`).
    json_schema: bool = false,
    /// True when `POST /v1/vision/score` supports batched `images: [...]` under one `VramArbiter` lease (`#144`).
    vqa_score_batch: bool = false,
    /// True when `no_disk_cache: true` is supported to forbid L3 NVMe reads/writes (`#160`).
    no_disk_cache: bool = true,
    /// True when streaming `Aegis256` L3 NVMe encryption & `/v1/cache/key` are supported (`#160`).
    kv_encryption: bool = true,
};

/// Errors returned while formatting/tokenizing chat or completion prompts.
pub const EncodeError = error{
    OutOfMemory,
    ContextExceeded,
    InvalidRole,
    UnsupportedTools,
    TokenizeFailed,
};

/// Unified chat prompt input handed by `chat_http` to `LlmBackend.chatFormat`.
pub const ChatFormatRequest = struct {
    /// Raw OpenAI JSON messages (preserves structured `tool_calls`, `tool_call_id`, `name`).
    raw_messages: []const openai.MessageJson,
    /// Extracted tokenizer messages with decoded multimodal `content_parts` (`.image` / `.text`).
    messages: []const tokenizer.ChatMessage,
    /// Optional raw OpenAI `tools` JSON array.
    tools: ?[]const std.json.Value = null,
    /// Resolved reasoning effort (`off`, `low`, `medium`, `high`).
    reasoning_effort: tokenizer.ReasoningEffort = .off,
    /// Append the assistant generation prompt prefix.
    add_generation_prompt: bool = true,
};

/// Distinguishes `/v1/chat/completions` from raw `/v1/completions`.
pub const RequestKind = enum {
    chat,
    completion,
};

/// Unified streaming output sink bridging `LlmBackend` generation to `chat_http`
/// (both SSE streaming writers and non-streaming response accumulators).
pub const StreamSink = struct {
    ctx: *anyopaque,
    onDeltaFn: *const fn (ctx: *anyopaque, kind: common.DeltaKind, text: []const u8) common.Error!void,
    onToolCallFn: ?*const fn (ctx: *anyopaque, index: u32, call: *const tool_call.ToolCall) common.Error!void = null,

    /// Delivers a UTF-8 `.content` or `.reasoning` delta slice.
    pub fn emitDelta(self: StreamSink, kind: common.DeltaKind, text: []const u8) common.Error!void {
        if (text.len == 0) return;
        return self.onDeltaFn(self.ctx, kind, text);
    }

    /// Delivers a natively parsed OpenAI tool call (`capabilities().native_tool_calls == true`).
    pub fn emitToolCall(self: StreamSink, index: u32, call: *const tool_call.ToolCall) common.Error!void {
        const cb = self.onToolCallFn orelse return;
        return cb(self.ctx, index, call);
    }

    /// Zero-overhead view as a legacy text-only `common.DeltaSink`.
    pub fn asDeltaSink(self: StreamSink) common.DeltaSink {
        return .{
            .ctx = self.ctx,
            .emitFn = self.onDeltaFn,
        };
    }
};

/// Unified generation request passed from `chat_http` to `LlmBackend.generate`.
pub const GenerateRequest = struct {
    kind: RequestKind = .chat,
    prompt_ids: []const u32,
    opts: common.GenerateOptions,
    session_id: ?scheduler.SessionId = null,
    /// Decoded RGB images from OpenAI `image_url` parts. When non-empty,
    /// `LlmBackend.generate` dispatches to `vtable.prefillMultimodal` so vision
    /// backends (Qwen4 Vision, NemoChonk Pixtral `#128`) plug in without
    /// touching HTTP/OpenAI parsing.
    raw_images: []vision.RgbImage = &.{},
    /// Optional lock-free `MetricsStore` updated live across prefill chunks & decode steps (`#134`).
    live_metrics: ?*metrics.MetricsStore = null,
    /// Optional per-request lifecycle progress tracker driving `GET /v1/metrics` `"requests"` and SSE progress (`#188`).
    progress: ?*progress.RequestProgress = null,
};

/// Parameters for an explicit host-driven speculative decode step (`stepSpeculative`).
pub const SpeculativeStepRequest = struct {
    /// Maximum number of speculative draft tokens to propose/verify in this round.
    draft_k: u32 = 2,
    /// Sampling parameters for target verification / rejection sampling.
    sampling: sampler.Params = .{},
};

/// Result of a single host-driven speculative decode round (`stepSpeculative`).
pub const SpeculativeStepResult = struct {
    /// Total tokens accepted and emitted in this round (`>= 1` unless already at EOS).
    accepted_tokens: u32 = 0,
    /// Speculative draft tokens proposed in this round.
    drafted_tokens: u32 = 0,
    /// Speculative draft tokens accepted (excluding the free bonus token).
    accepted_draft_tokens: u32 = 0,
    /// True when EOS or a stop condition ended generation.
    finished: bool = false,
};

/// Per-clause raw logit + calibrated `VQAScore` output returned by `LlmBackend.scoreVision` (`#131`).
pub const VisionClauseScore = struct {
    logit_yes: f32,
    logit_no: f32,
    p_yes: f64,
};

/// Opaque identifier returned by `snapshotPrefix` and accepted by `restorePrefix`.
pub const PrefixSnapshotId = u64;

/// Unified elastic MoE VRAM telemetry returned by `GET /v1/vram/budget`.
pub const ElasticStatus = struct {
    vram_moe_mib: u64 = 0,
    host_mirror_mib: u64 = 0,
    allocated_slabs: u32 = 0,
    max_slabs: u32 = 0,
    resident_experts: u32 = 0,
    total_experts: u32 = 0,
    policy: elastic_moe.Policy = .auto,
    active_policy: elastic_moe.Policy = .auto,
    hit_rate: f64 = 1.0,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    total_promotions: u64 = 0,
    vram_ceiling_mib: u64 = 0,
    vram_used_mib: u64 = 0,
    vram_breakdown: ?metrics.VramBreakdown = null,
};

/// Unified elastic MoE resize request (`POST /v1/vram/budget`).
pub const ElasticResizeRequest = struct {
    moe_vram_mib: ?u64 = null,
    free_mib: ?u64 = null,
    vram_ceiling_mib: ?u64 = null,
    auto_vram: ?bool = null,
    policy: ?elastic_moe.Policy = null,
    sync_hydrate: bool = false,
};

/// Unified elastic MoE resize result (`POST /v1/vram/budget`).
pub const ElasticResizeResult = struct {
    target_moe_mib: u64 = 0,
    actual_moe_mib: u64 = 0,
    allocated_slabs: u32 = 0,
    resident_experts: u32 = 0,
    elapsed_ms: f64 = 0.0,
    policy: elastic_moe.Policy = .auto,
    auto_vram: bool = false,
    vram_ceiling_mib: u64 = 0,
    vram_used_mib: u64 = 0,
};

/// Errors returned by `LlmBackend.resizeElastic`.
pub const ElasticResizeError = error{
    ElasticVramNotEnabled,
    ResizeFailed,
};

/// Unified `POST /v1/vram/policy` payload passed to `LlmBackend.applyVramPolicy`.
pub const VramPolicyUpdate = struct {
    ceiling_mib: ?u64 = null,
    moe_min_mib: ?u64 = null,
    kv_hot_min_mib: ?u64 = null,
    max_pinned_mib: ?u64 = null,
    auto_vram: ?bool = null,
    preset: ?[]const u8 = null,
    modes: []const hub_mod.ModeUpdate = &.{},
    preload: []const vram_arbiter.ResourceId = &.{},
    evict: []const vram_arbiter.ResourceId = &.{},
};

/// Unified `POST /v1/vram/workflows` payload passed to `LlmBackend.applyVramWorkflows`.
pub const VramWorkflowsUpdate = struct {
    preset: ?[]const u8 = null,
    rules: []const vram_arbiter.WorkflowRule = &.{},
    replace: bool = true,
    reset_learning: bool = false,
};

/// Errors returned by `LlmBackend` dynamic model lifecycle operations (`#148`).
pub const ModelOpError = error{
    UnknownModel,
    ModelBusy,
    LoadFailed,
    NoModelLoaded,
    CudaContextPoisoned,
    VramLimitExceeded,
    OutOfMemory,
};

/// Result of pre-checking whether `requested_model` is already resident or must be loaded (`#188`).
pub const ModelTargetCheck = union(enum) {
    ready: []const u8,
    needs_load: []const u8,
};

/// Scoped in-flight inference lease returned by `LlmBackend.ensureModelLoaded` (`#148`).
/// Keeps the active model pinned against concurrent unload/swap until released.
pub const ModelLease = struct {
    backend: LlmBackend,
    active: bool = false,

    /// Releases the in-flight inference reference on the active model.
    pub fn release(self: ModelLease) void {
        if (!self.active) return;
        if (self.backend.vtable.releaseModel) |f| f(self.backend.ptr);
    }
};

/// Optional `LlmBackend` hooks that wrapper backends (`ModelManagerBackend`) must report
/// dynamically based on the currently loaded model (`#175`).
pub const OptionalHook = enum {
    prefill_multimodal,
    score_vision,
    score_vision_batch,
    step_speculative,
    snapshot_prefix,
    restore_prefix,
};

/// Thin host-side polymorphic interface over any LLM inference backend served by
/// `neutrino-serve` (`#126`).
pub const LlmBackend = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    /// Function pointer table implemented by concrete serving backends.
    pub const VTable = struct {
        /// Returns static model metadata and default sampling parameters.
        modelInfo: *const fn (ptr: *anyopaque) ModelInfo,
        /// Returns supported endpoint/feature capabilities.
        capabilities: *const fn (ptr: *anyopaque) Capabilities,
        /// Returns a thread-safe live telemetry snapshot for `/health`, `/v1/metrics`, `/v1/capabilities`.
        telemetry: *const fn (ptr: *anyopaque) hub_mod.TelemetrySnapshot,
        /// Formats and tokenizes chat messages + optional tool schemas into prompt token IDs.
        chatFormat: *const fn (ptr: *anyopaque, ra: Allocator, req: ChatFormatRequest) EncodeError![]u32,
        /// Tokenizes raw UTF-8 text into token IDs (used by `/v1/completions` and session helpers).
        encodeText: *const fn (ptr: *anyopaque, ra: Allocator, text: []const u8, add_special: bool) EncodeError![]u32,
        /// Prefix-cached delta prefill + streaming generation for text prompts.
        prefillDelta: *const fn (ptr: *anyopaque, req: GenerateRequest, sink: ?StreamSink) common.Error!common.GenerateStats,
        /// Optional multimodal vision prefill + generation hook (Qwen4 Vision, NemoChonk Pixtral `#128`).
        prefillMultimodal: ?*const fn (ptr: *anyopaque, req: GenerateRequest, sink: ?StreamSink) common.Error!common.GenerateStats = null,
        /// Optional fine-grained speculative decode round hook for step-driven backends.
        stepSpeculative: ?*const fn (ptr: *anyopaque, req: SpeculativeStepRequest, sink: ?StreamSink) common.Error!SpeculativeStepResult = null,
        /// Optional explicit prefix snapshot hook (returns opaque snapshot handle).
        snapshotPrefix: ?*const fn (ptr: *anyopaque, tokens: []const u32) common.Error!PrefixSnapshotId = null,
        /// Optional explicit prefix restore hook (returns restored token count).
        restorePrefix: ?*const fn (ptr: *anyopaque, snapshot_id: PrefixSnapshotId) common.Error!u32 = null,
        /// Optional live VRAM + host-mmap breakdown override (defaults to `telemetry().vram_breakdown`).
        vramBreakdown: ?*const fn (ptr: *anyopaque) ?metrics.VramBreakdown = null,
        /// Optional pointer to the backend's sovereign `VramArbiter` (shared with auxiliary engines).
        arbiter: ?*const fn (ptr: *anyopaque) ?*vram_arbiter.VramArbiter = null,
        /// Optional `GET /v1/vram/status` snapshot hook.
        vramStatus: ?*const fn (ptr: *anyopaque) ?vram_arbiter.StatusSnapshot = null,
        /// Optional `GET /v1/vram/budget` status hook.
        elasticStatus: ?*const fn (ptr: *anyopaque) ?ElasticStatus = null,
        /// Optional `POST /v1/vram/budget` dynamic elastic resize hook.
        resizeElastic: ?*const fn (ptr: *anyopaque, req: ElasticResizeRequest) ElasticResizeError!ElasticResizeResult = null,
        /// Optional `POST /v1/vram/policy` hook.
        applyVramPolicy: ?*const fn (ptr: *anyopaque, upd: VramPolicyUpdate) ?vram_arbiter.StatusSnapshot = null,
        /// Optional `POST /v1/vram/workflows` hook.
        applyVramWorkflows: ?*const fn (ptr: *anyopaque, upd: VramWorkflowsUpdate) ?vram_arbiter.StatusSnapshot = null,
        /// Optional periodic auto-VRAM watchdog tick invoked from `serveHttp`'s watchdog thread.
        tickAutoVram: ?*const fn (ptr: *anyopaque, now_ms: i64) void = null,
        /// Optional check for whether `serveHttp` should spawn the periodic auto-VRAM watchdog thread.
        wantsAutoVramWatchdog: ?*const fn (ptr: *anyopaque, config_auto_vram: bool) bool = null,
        /// Optional backend-owned `MetricsStore` (when `null`, `serveHttp` allocates its own).
        metricsStore: ?*const fn (ptr: *anyopaque) ?*metrics.MetricsStore = null,
        /// Optional blocking main-thread GPU scheduler loop (e.g. `MultiClientHub.runSchedulerLoop`).
        runEventLoop: ?*const fn (ptr: *anyopaque) void = null,
        /// Optional signal to stop `runEventLoop` cleanly during shutdown.
        stopEventLoop: ?*const fn (ptr: *anyopaque) void = null,
        /// Optional control-plane RPC dispatcher for `/v1/sessions*` and `/v1/cache*`.
        runControl: ?*const fn (ptr: *anyopaque, op: hub_mod.ControlOp) hub_mod.ControlResult = null,
        /// Optional lock-free cancellation signal for an active generation (`POST /v1/cancel`).
        cancelActive: ?*const fn (ptr: *anyopaque) bool = null,
        /// Optional Qwen4 BPE tokenizer hook for native `/v1/vision/score` (`VQAScore`, `#113`).
        qwen4Tokenizer: ?*const fn (ptr: *anyopaque) ?*const tokenizer.Tokenizer = null,
        /// Optional native 1-pass `VQAScore` hook (`POST /v1/vision/score`, `#131`).
        scoreVision: ?*const fn (
            ptr: *anyopaque,
            ra: Allocator,
            image: *const vision.RgbImage,
            clauses: []const []const u8,
            out_scores: []VisionClauseScore,
        ) common.Error!void = null,
        /// Optional multi-image batch `VQAScore` hook under a single `VramArbiter` lease (`#144`).
        scoreVisionBatch: ?*const fn (
            ptr: *anyopaque,
            ra: Allocator,
            images: []const vision.RgbImage,
            clauses: []const []const u8,
            out_scores: []VisionClauseScore,
        ) common.Error!void = null,
        /// Optional multi-model catalog JSON renderer for `GET /v1/models` & `GET /models` (`#148`).
        listModelsJson: ?*const fn (ptr: *anyopaque, gpa: Allocator) Allocator.Error![]u8 = null,
        /// Optional explicit model load/swap hook for `POST /v1/models/load` (`#148`).
        loadModel: ?*const fn (ptr: *anyopaque, id: []const u8) ModelOpError!void = null,
        /// Optional explicit model unload hook for `POST /v1/models/unload` (`#148`).
        unloadModel: ?*const fn (ptr: *anyopaque, id: ?[]const u8, force: bool) ModelOpError!void = null,
        /// Optional inference-time model acquire / autoload hook (`#148`). Never called by `GET` routes.
        ensureModelLoaded: ?*const fn (ptr: *anyopaque, requested_model: ?[]const u8) ModelOpError!void = null,
        /// Optional inference-time model acquire hook with per-request `room`/`load` progress (`#188`).
        ensureModelLoadedWithProgress: ?*const fn (ptr: *anyopaque, requested_model: ?[]const u8, prog: ?*progress.RequestProgress) ModelOpError!void = null,
        /// Optional read-only pre-check for whether `requested_model` is ready or needs autoload/swap (`#188`).
        checkModelTarget: ?*const fn (ptr: *anyopaque, requested_model: ?[]const u8) ModelOpError!ModelTargetCheck = null,
        /// Optional release paired with `ensureModelLoaded` (`#148`).
        releaseModel: ?*const fn (ptr: *anyopaque) void = null,
        /// Optional structured VRAM refusal details from the last failed model load (`#191`).
        lastVramLoadRefusal: ?*const fn (ptr: *anyopaque) ?vram_arbiter.VramLoadRefusal = null,
        /// Optional dynamic hook predicate for wrapper backends (`ModelManagerBackend`, `#175`).
        hasHook: ?*const fn (ptr: *anyopaque, hook: OptionalHook) bool = null,
    };

    /// Returns static model metadata and default sampling parameters.
    pub fn modelInfo(self: LlmBackend) ModelInfo {
        return self.vtable.modelInfo(self.ptr);
    }

    /// Returns the advertised model name.
    pub fn modelName(self: LlmBackend) []const u8 {
        return self.modelInfo().model_name;
    }

    /// Returns the configured context ceiling in tokens.
    pub fn maxContext(self: LlmBackend) u32 {
        return self.modelInfo().max_ctx;
    }

    /// Returns supported endpoint/feature capabilities.
    pub fn capabilities(self: LlmBackend) Capabilities {
        return self.vtable.capabilities(self.ptr);
    }

    /// True when multimodal vision inputs are enabled and `prefillMultimodal` is wired.
    pub fn hasVision(self: LlmBackend) bool {
        return self.capabilities().vision and self.hasMultimodalPrefill();
    }

    /// True when the active backend supports `prefillMultimodal` (`#175`).
    pub fn hasMultimodalPrefill(self: LlmBackend) bool {
        if (self.vtable.hasHook) |f| return f(self.ptr, .prefill_multimodal);
        return self.vtable.prefillMultimodal != null;
    }

    /// Returns a thread-safe telemetry snapshot.
    pub fn telemetry(self: LlmBackend) hub_mod.TelemetrySnapshot {
        return self.vtable.telemetry(self.ptr);
    }

    /// Returns the detailed VRAM + host-mmap breakdown when supported by the backend.
    pub fn vramBreakdown(self: LlmBackend) ?metrics.VramBreakdown {
        if (self.vtable.vramBreakdown) |f| return f(self.ptr);
        return self.telemetry().vram_breakdown;
    }

    /// Returns a `metrics.ServerSnapshot` ready for `MetricsStore.renderJson`.
    pub fn metricsSnapshot(self: LlmBackend) metrics.ServerSnapshot {
        return serverSnapshotFromTelemetry(self.modelName(), self.telemetry());
    }

    /// Returns the backend's `VramArbiter` if one is attached.
    pub fn arbiter(self: LlmBackend) ?*vram_arbiter.VramArbiter {
        const f = self.vtable.arbiter orelse return null;
        return f(self.ptr);
    }

    /// Formats and tokenizes chat messages + optional tools into prompt token IDs.
    pub fn chatFormat(self: LlmBackend, ra: Allocator, req: ChatFormatRequest) EncodeError![]u32 {
        return self.vtable.chatFormat(self.ptr, ra, req);
    }

    /// Tokenizes raw UTF-8 text into token IDs.
    pub fn encodeText(self: LlmBackend, ra: Allocator, text: []const u8, add_special: bool) EncodeError![]u32 {
        return self.vtable.encodeText(self.ptr, ra, text, add_special);
    }

    /// Prefix-cached delta prefill + generation for text prompts.
    pub fn prefillDelta(self: LlmBackend, req: GenerateRequest, sink: ?StreamSink) common.Error!common.GenerateStats {
        return self.vtable.prefillDelta(self.ptr, req, sink);
    }

    /// Multimodal vision prefill + generation hook (`#128` Pixtral Vision + Qwen4 Vision).
    pub fn prefillMultimodal(self: LlmBackend, req: GenerateRequest, sink: ?StreamSink) common.Error!common.GenerateStats {
        const f = self.vtable.prefillMultimodal orelse return error.CallbackFailed;
        return f(self.ptr, req, sink);
    }

    /// Unified generation entry point: routes multimodal requests (`raw_images.len > 0`)
    /// through `prefillMultimodal` and text-only requests through `prefillDelta`.
    pub fn generate(self: LlmBackend, req: GenerateRequest, sink: ?StreamSink) common.Error!common.GenerateStats {
        if (req.raw_images.len > 0) {
            return self.prefillMultimodal(req, sink);
        }
        return self.prefillDelta(req, sink);
    }

    /// Runs one explicit host-driven speculative decode round if supported.
    pub fn stepSpeculative(
        self: LlmBackend,
        req: SpeculativeStepRequest,
        sink: ?StreamSink,
    ) common.Error!SpeculativeStepResult {
        const f = self.vtable.stepSpeculative orelse return error.CallbackFailed;
        return f(self.ptr, req, sink);
    }

    /// Saves a prefix KV/recurrent checkpoint if supported by the backend.
    pub fn snapshotPrefix(self: LlmBackend, tokens: []const u32) common.Error!PrefixSnapshotId {
        const f = self.vtable.snapshotPrefix orelse return error.CallbackFailed;
        return f(self.ptr, tokens);
    }

    /// Restores a previously saved prefix checkpoint if supported by the backend.
    pub fn restorePrefix(self: LlmBackend, snapshot_id: PrefixSnapshotId) common.Error!u32 {
        const f = self.vtable.restorePrefix orelse return error.CallbackFailed;
        return f(self.ptr, snapshot_id);
    }

    /// Signals cooperative cancellation of an active generation (`POST /v1/cancel`).
    pub fn cancelActive(self: LlmBackend) bool {
        const f = self.vtable.cancelActive orelse return false;
        return f(self.ptr);
    }

    /// Returns a `VramArbiter v2` status snapshot when supported.
    pub fn vramStatus(self: LlmBackend) ?vram_arbiter.StatusSnapshot {
        if (self.vtable.vramStatus) |f| return f(self.ptr);
        if (self.arbiter()) |arb| return arb.statusSnapshot();
        return null;
    }

    /// Returns live elastic MoE VRAM budget status when elastic offloading is active.
    pub fn elasticStatus(self: LlmBackend) ?ElasticStatus {
        const f = self.vtable.elasticStatus orelse return null;
        return f(self.ptr);
    }

    /// Dynamically resizes elastic MoE VRAM slabs or updates the auto-VRAM ceiling.
    pub fn resizeElastic(self: LlmBackend, req: ElasticResizeRequest) ElasticResizeError!ElasticResizeResult {
        const f = self.vtable.resizeElastic orelse return error.ElasticVramNotEnabled;
        return f(self.ptr, req);
    }

    /// Applies `POST /v1/vram/policy` bounds, presets, modes, preloads, and evictions.
    pub fn applyVramPolicy(self: LlmBackend, upd: VramPolicyUpdate) ?vram_arbiter.StatusSnapshot {
        const f = self.vtable.applyVramPolicy orelse return null;
        return f(self.ptr, upd);
    }

    /// Applies `POST /v1/vram/workflows` predictive transition rules or presets.
    pub fn applyVramWorkflows(self: LlmBackend, upd: VramWorkflowsUpdate) ?vram_arbiter.StatusSnapshot {
        const f = self.vtable.applyVramWorkflows orelse return null;
        return f(self.ptr, upd);
    }

    /// True when `serveHttp` should spawn the periodic auto-VRAM watchdog thread.
    pub fn wantsAutoVramWatchdog(self: LlmBackend, config_auto_vram: bool) bool {
        if (self.vtable.tickAutoVram == null) return false;
        if (self.vtable.wantsAutoVramWatchdog) |f| return f(self.ptr, config_auto_vram);
        return config_auto_vram;
    }

    /// Invokes one periodic auto-VRAM tick from `serveHttp`'s watchdog thread.
    pub fn tickAutoVram(self: LlmBackend, now_ms: i64) void {
        if (self.vtable.tickAutoVram) |f| f(self.ptr, now_ms);
    }

    /// Returns a backend-owned `MetricsStore`, or `null` so `serveHttp` uses its own.
    pub fn metricsStore(self: LlmBackend) ?*metrics.MetricsStore {
        const f = self.vtable.metricsStore orelse return null;
        return f(self.ptr);
    }

    /// True when the backend runs a blocking GPU scheduler loop on the main thread.
    pub fn hasEventLoop(self: LlmBackend) bool {
        return self.vtable.runEventLoop != null;
    }

    /// Runs the backend's blocking main-thread GPU scheduler loop (if any).
    pub fn runEventLoop(self: LlmBackend) void {
        if (self.vtable.runEventLoop) |f| f(self.ptr);
    }

    /// Signals the backend's blocking main-thread GPU scheduler loop to stop.
    pub fn stopEventLoop(self: LlmBackend) void {
        if (self.vtable.stopEventLoop) |f| f(self.ptr);
    }

    /// True when the backend supports dynamic multi-model load/unload (`--daemon`, `#148`).
    pub fn hasModelManager(self: LlmBackend) bool {
        return self.vtable.loadModel != null;
    }

    /// Renders a custom multi-model `/v1/models` JSON payload if supported, or `null` for single-model default.
    pub fn listModelsJson(self: LlmBackend, gpa: Allocator) Allocator.Error!?[]u8 {
        const f = self.vtable.listModelsJson orelse return null;
        return try f(self.ptr, gpa);
    }

    /// Loads or hot-swaps to `id` (`POST /v1/models/load`, `#148`).
    pub fn loadModel(self: LlmBackend, id: []const u8) ModelOpError!void {
        if (self.vtable.loadModel) |f| return f(self.ptr, id);
        if (std.mem.eql(u8, id, self.modelName())) return;
        return error.UnknownModel;
    }

    /// Unloads the active model (`POST /v1/models/unload`, `#148`).
    pub fn unloadModel(self: LlmBackend, id: ?[]const u8, force: bool) ModelOpError!void {
        const f = self.vtable.unloadModel orelse return error.ModelBusy;
        return f(self.ptr, id, force);
    }

    /// Pre-validates `requested_model` without loading it, reporting whether it is ready or needs load/swap (`#188`).
    pub fn checkModelTarget(self: LlmBackend, requested_model: ?[]const u8) ModelOpError!ModelTargetCheck {
        if (self.vtable.checkModelTarget) |f| return f(self.ptr, requested_model);
        return .{ .ready = self.modelName() };
    }

    /// Ensures the requested (or active/default) model is loaded for an inference call and
    /// returns a scoped `ModelLease` pinning it until the request finishes (`#148`).
    pub fn ensureModelLoaded(self: LlmBackend, requested_model: ?[]const u8) ModelOpError!ModelLease {
        return self.ensureModelLoadedWithProgress(requested_model, null);
    }

    /// Like `ensureModelLoaded`, forwarding `room` and `load` progress into `prog` (`#188`).
    pub fn ensureModelLoadedWithProgress(
        self: LlmBackend,
        requested_model: ?[]const u8,
        prog: ?*progress.RequestProgress,
    ) ModelOpError!ModelLease {
        if (self.vtable.ensureModelLoadedWithProgress) |f| {
            try f(self.ptr, requested_model, prog);
            return .{ .backend = self, .active = true };
        }
        const f = self.vtable.ensureModelLoaded orelse return .{ .backend = self, .active = false };
        try f(self.ptr, requested_model);
        return .{ .backend = self, .active = true };
    }

    /// Returns details of the most recent model-load VRAM refusal, if any (`#191`).
    pub fn lastVramLoadRefusal(self: LlmBackend) ?vram_arbiter.VramLoadRefusal {
        const f = self.vtable.lastVramLoadRefusal orelse return null;
        return f(self.ptr);
    }

    /// Returns details of the most recent ephemeral stage VRAM shortage, if any (`#208`).
    pub fn lastVramShortage(self: LlmBackend) ?vram_arbiter.VramShortage {
        const arb = self.arbiter() orelse return null;
        return arb.lastShortage();
    }

    /// Executes a multi-client session/cache control RPC when supported.
    pub fn runControl(self: LlmBackend, op: hub_mod.ControlOp) ?hub_mod.ControlResult {
        const f = self.vtable.runControl orelse return null;
        return f(self.ptr, op);
    }

    /// Returns the Qwen4 BPE tokenizer when available (used by `/v1/vision/score`).
    pub fn qwen4Tokenizer(self: LlmBackend) ?*const tokenizer.Tokenizer {
        const f = self.vtable.qwen4Tokenizer orelse return null;
        return f(self.ptr);
    }

    /// True when the active backend implements the unified `scoreVision` hook (`#131`, `#175`).
    pub fn hasScoreVisionHook(self: LlmBackend) bool {
        if (self.vtable.hasHook) |f| return f(self.ptr, .score_vision);
        return self.vtable.scoreVision != null;
    }

    /// True when the active backend implements the batched `scoreVisionBatch` hook (`#144`, `#175`).
    pub fn hasScoreVisionBatchHook(self: LlmBackend) bool {
        if (self.vtable.hasHook) |f| return f(self.ptr, .score_vision_batch);
        return self.vtable.scoreVisionBatch != null;
    }

    /// Evaluates 1-pass `VQAScore` clauses against `image` via `vtable.scoreVision` (`#131`).
    pub fn scoreVision(
        self: LlmBackend,
        ra: Allocator,
        image: *const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []VisionClauseScore,
    ) common.Error!void {
        const f = self.vtable.scoreVision orelse return error.CallbackFailed;
        return f(self.ptr, ra, image, clauses, out_scores);
    }

    /// Evaluates 1-pass `VQAScore` clauses for a batch of `images` under one `VramArbiter` lease (`#144`).
    pub fn scoreVisionBatch(
        self: LlmBackend,
        ra: Allocator,
        images: []const vision.RgbImage,
        clauses: []const []const u8,
        out_scores: []VisionClauseScore,
    ) common.Error!void {
        if (self.vtable.scoreVisionBatch) |f| {
            return f(self.ptr, ra, images, clauses, out_scores);
        }
        const f = self.vtable.scoreVision orelse return error.CallbackFailed;
        for (images, 0..) |*img, idx| {
            try f(self.ptr, ra, img, clauses, out_scores[idx * clauses.len ..][0..clauses.len]);
        }
    }
};

/// Converts a `TelemetrySnapshot` into a `metrics.ServerSnapshot` for `/v1/metrics`.
pub fn serverSnapshotFromTelemetry(active_model: []const u8, t: hub_mod.TelemetrySnapshot) metrics.ServerSnapshot {
    return .{
        .model = active_model,
        .max_ctx = t.max_ctx,
        .prefill_rows = t.prefill_rows,
        .vram_used_mib = t.vram_used_mib,
        .vram_total_mib = t.vram_total_mib,
        .active_slots = @intCast(t.active_slots),
        .max_slots = @intCast(t.max_slots),
        .queued_requests = @intCast(t.queued_requests),
        .kv_used_tokens = t.kv_used_tokens,
        .kv_total_tokens = t.kv_total_tokens,
        .shared_prefix_pages = @intCast(t.shared_prefix_pages),
        .aggregate_decode_tps = t.aggregate_decode_tps,
        .aggregate_prefill_tps = t.aggregate_prefill_tps,
        .elastic_enabled = t.elastic_enabled,
        .auto_vram = t.auto_vram,
        .vram_ceiling_mib = t.vram_ceiling_mib,
        .moe_vram_mib = t.moe_vram_mib,
        .moe_resident_pct = t.moe_resident_pct,
        .moe_hit_rate = t.moe_hit_rate,
        .moe_policy = t.moe_policy.asStr(),
        .aux_vram_mib = t.aux.total_aux_vram_mib,
        .aux_pinned_mib = t.aux.total_aux_pinned_mib,
        .prefetch_hits = t.aux.prefetch_hits,
        .prefetch_wasted = t.aux.prefetch_wasted,
        .vram_breakdown = t.vram_breakdown,
    };
}

/// Applies a `VramPolicyUpdate` directly onto a `VramArbiter` instance and returns
/// the updated `StatusSnapshot` (shared by NemoChonk and future arbiter-backed adapters).
pub fn applyPolicyToArbiter(
    arb: *vram_arbiter.VramArbiter,
    io: std.Io,
    upd: VramPolicyUpdate,
) vram_arbiter.StatusSnapshot {
    if (upd.preset) |pr| _ = arb.applyPreset(pr);
    arb.setBounds(upd.ceiling_mib, upd.moe_min_mib, upd.kv_hot_min_mib, upd.max_pinned_mib, upd.auto_vram);
    for (upd.modes) |mu| arb.setResourceMode(mu.res, mu.mode);
    for (upd.evict) |ev_r| _ = arb.evictResource(ev_r);
    const now_ms: i64 = @intCast(@divTrunc(std.Io.Clock.awake.now(io).nanoseconds, std.time.ns_per_ms));
    for (upd.preload) |pl_r| _ = arb.preloadResource(pl_r, now_ms);
    return arb.statusSnapshot();
}

/// Applies a `VramWorkflowsUpdate` directly onto a `VramArbiter` instance and
/// returns the updated `StatusSnapshot`.
pub fn applyWorkflowsToArbiter(
    arb: *vram_arbiter.VramArbiter,
    upd: VramWorkflowsUpdate,
) vram_arbiter.StatusSnapshot {
    if (upd.preset) |pr| {
        _ = arb.applyWorkflowPreset(pr, upd.replace);
    } else {
        _ = arb.setWorkflowRules(upd.rules, upd.replace, upd.reset_learning);
    }
    return arb.statusSnapshot();
}

/// Shared Qwen4 BPE chat prompt encoder used by both `MultiClientAdapter` and `SoloSessionAdapter`.
fn encodeQwen4Chat(
    tok: *const tokenizer.Tokenizer,
    max_ctx: u32,
    ra: Allocator,
    req: ChatFormatRequest,
) EncodeError![]u32 {
    var tools_block: ?[]u8 = null;
    if (req.tools) |tools| {
        if (tools.len > 0) {
            tools_block = try tool_call.formatToolsSection(ra, tools);
        }
    }
    var total_input_bytes: usize = if (tools_block) |tb| tb.len else 0;
    for (req.messages) |m| {
        total_input_bytes += m.content.len + m.reasoning_content.len + m.tool_calls_xml.len;
        for (m.tool_call_bodies) |b| total_input_bytes += b.len;
    }
    if (tok.exceedsMaxContextBytes(total_input_bytes, max_ctx)) {
        return error.ContextExceeded;
    }
    return tok.encodeChat(ra, req.messages, .{
        .reasoning_effort = req.reasoning_effort,
        .add_generation_prompt = req.add_generation_prompt,
        .tools_block = tools_block,
    }) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.InvalidRole => error.InvalidRole,
        error.UnsupportedTools => error.UnsupportedTools,
        else => error.TokenizeFailed,
    };
}

/// Resolves an elastic resize request (`moe_vram_mib` or `free_mib`) against `max_moe_mib`.
pub fn resolveTargetMoeMib(req: ElasticResizeRequest, max_moe_mib: u64) ?u64 {
    if (req.moe_vram_mib) |m| return m;
    if (req.free_mib) |f| return if (f >= max_moe_mib) 0 else max_moe_mib - f;
    return null;
}

/// Shared Qwen4 raw text encoder used by both `MultiClientAdapter` and `SoloSessionAdapter`.
fn encodeQwen4Text(
    tok: *const tokenizer.Tokenizer,
    max_ctx: u32,
    ra: Allocator,
    text: []const u8,
    add_special: bool,
) EncodeError![]u32 {
    if (tok.exceedsMaxContextBytes(text.len, max_ctx)) {
        return error.ContextExceeded;
    }
    return tok.encode(ra, text, add_special) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.TokenizeFailed,
    };
}

/// Thin `LlmBackend` adapter for Qwen4 multi-client `MultiClientHub` (`-Dmax-slots > 1`).
/// Compiled only when `scheduler.is_multi_client` is true so solo builds never instantiate
/// `ContinuousScheduler` (`#63`).
pub const MultiClientAdapter = if (scheduler.is_multi_client) struct {
    hub: *hub_mod.MultiClientHub,

    const vtable: LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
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
        .tickAutoVram = tickAutoVramImpl,
        .wantsAutoVramWatchdog = wantsWatchdogImpl,
        .metricsStore = metricsStoreImpl,
        .runEventLoop = runEventLoopImpl,
        .stopEventLoop = stopEventLoopImpl,
        .runControl = runControlImpl,
        .qwen4Tokenizer = qwen4TokenizerImpl,
    };

    /// Wraps `hub` as a thin `LlmBackend` adapter.
    pub fn init(hub: *hub_mod.MultiClientHub) @This() {
        return .{ .hub = hub };
    }

    /// Returns the polymorphic `LlmBackend` handle backed by `self`.
    pub fn asLlmBackend(self: *@This()) LlmBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn cast(ptr: *anyopaque) *@This() {
        return @ptrCast(@alignCast(ptr));
    }

    fn modelInfoImpl(ptr: *anyopaque) ModelInfo {
        const self = cast(ptr);
        const max_rows = spec_mod.default.main_model.limits.max_rows;
        const defaults = spec_mod.default.sampling_defaults;
        return .{
            .model_name = self.hub.sched.model_name,
            .max_ctx = scheduler.ContinuousScheduler.max_ctx,
            .mtp_depth = if (max_rows > 1) max_rows - 1 else 0,
            .prefill_chunk = scheduler.ContinuousScheduler.max_prefill_rows,
            .default_chat_sampling = defaults.thinking,
            .default_chat_sampling_off = defaults.non_thinking,
            .sampling_presets = self.hub.config.sampling_presets,
        };
    }

    fn capabilitiesImpl(ptr: *anyopaque) Capabilities {
        const self = cast(ptr);
        const has_vis = self.hub.sched.hasVision();
        return .{
            .vision = has_vis,
            .vqa_score = has_vis,
            .vqa_score_batch = has_vis,
            .elastic_vram = self.hub.sched.elasticStats() != null,
            .vram_arbiter = true,
            .sessions = true,
            .cache_control = true,
            .concurrent_http = true,
            .native_tool_calls = false,
            .max_slots = scheduler.ContinuousScheduler.max_slots,
            .cancel_by_request_id = true,
            .judge = true,
            .latent_steps = true,
            .json_schema = true,
        };
    }

    fn telemetryImpl(ptr: *anyopaque) hub_mod.TelemetrySnapshot {
        return cast(ptr).hub.snapshotTelemetry();
    }

    fn chatFormatImpl(ptr: *anyopaque, ra: Allocator, req: ChatFormatRequest) EncodeError![]u32 {
        const self = cast(ptr);
        return encodeQwen4Chat(&self.hub.sched.tok, scheduler.ContinuousScheduler.max_ctx, ra, req);
    }

    fn encodeTextImpl(ptr: *anyopaque, ra: Allocator, text: []const u8, add_special: bool) EncodeError![]u32 {
        const self = cast(ptr);
        return encodeQwen4Text(&self.hub.sched.tok, scheduler.ContinuousScheduler.max_ctx, ra, text, add_special);
    }

    fn prefillDeltaImpl(ptr: *anyopaque, req: GenerateRequest, sink: ?StreamSink) common.Error!common.GenerateStats {
        const self = cast(ptr);
        const delta_sink: ?common.DeltaSink = if (sink) |s| s.asDeltaSink() else null;
        return self.hub.generateWithProgress(req.prompt_ids, req.opts, delta_sink, req.session_id, &.{}, req.progress);
    }

    fn prefillMultimodalImpl(ptr: *anyopaque, req: GenerateRequest, sink: ?StreamSink) common.Error!common.GenerateStats {
        const self = cast(ptr);
        const delta_sink: ?common.DeltaSink = if (sink) |s| s.asDeltaSink() else null;
        return self.hub.generateWithProgress(req.prompt_ids, req.opts, delta_sink, req.session_id, req.raw_images, req.progress);
    }

    fn arbiterImpl(ptr: *anyopaque) ?*vram_arbiter.VramArbiter {
        return cast(ptr).hub.sched.activeArbiter();
    }

    fn vramStatusImpl(ptr: *anyopaque) ?vram_arbiter.StatusSnapshot {
        return switch (cast(ptr).hub.runControl(.get_vram_status)) {
            .vram_status => |st| st,
            else => null,
        };
    }

    fn elasticStatusImpl(ptr: *anyopaque) ?ElasticStatus {
        const self = cast(ptr);
        return switch (self.hub.runControl(.get_vram_budget)) {
            .vram_stats => |maybe_st| if (maybe_st) |st| blk: {
                const snap = self.hub.snapshotTelemetry();
                break :blk .{
                    .vram_moe_mib = st.vram_moe_mib,
                    .host_mirror_mib = st.host_mirror_mib,
                    .allocated_slabs = st.allocated_slabs,
                    .max_slabs = st.max_slabs,
                    .resident_experts = st.resident_experts,
                    .total_experts = st.total_experts,
                    .policy = st.policy,
                    .active_policy = st.active_policy,
                    .hit_rate = st.hit_rate,
                    .total_hits = st.total_hits,
                    .total_misses = st.total_misses,
                    .total_promotions = st.total_promotions,
                    .vram_ceiling_mib = snap.vram_ceiling_mib,
                    .vram_used_mib = snap.vram_used_mib,
                };
            } else null,
            else => null,
        };
    }

    fn resizeElasticImpl(ptr: *anyopaque, req: ElasticResizeRequest) ElasticResizeError!ElasticResizeResult {
        const self = cast(ptr);
        const target_moe_mib = resolveTargetMoeMib(req, elastic_moe.host_mirror_bytes >> 20);

        return switch (self.hub.runControl(.{ .set_vram_budget = .{
            .target_moe_mib = target_moe_mib,
            .vram_ceiling_mib = req.vram_ceiling_mib,
            .auto_vram = req.auto_vram,
            .policy = req.policy,
            .sync_hydrate = req.sync_hydrate,
        } })) {
            .vram_budget => |br| blk: {
                const snap = self.hub.snapshotTelemetry();
                break :blk .{
                    .target_moe_mib = br.target_moe_mib,
                    .actual_moe_mib = br.actual_moe_mib,
                    .allocated_slabs = br.allocated_slabs,
                    .resident_experts = br.resident_experts,
                    .elapsed_ms = br.elapsed_ms,
                    .policy = br.policy,
                    .auto_vram = snap.auto_vram,
                    .vram_ceiling_mib = snap.vram_ceiling_mib,
                    .vram_used_mib = snap.vram_used_mib,
                };
            },
            .err => |err| switch (err) {
                error.ElasticVramNotEnabled => error.ElasticVramNotEnabled,
                else => error.ResizeFailed,
            },
            else => error.ResizeFailed,
        };
    }

    fn applyVramPolicyImpl(ptr: *anyopaque, upd: VramPolicyUpdate) ?vram_arbiter.StatusSnapshot {
        return switch (cast(ptr).hub.runControl(.{ .set_vram_policy = .{
            .ceiling_mib = upd.ceiling_mib,
            .moe_min_mib = upd.moe_min_mib,
            .kv_hot_min_mib = upd.kv_hot_min_mib,
            .max_pinned_mib = upd.max_pinned_mib,
            .auto_vram = upd.auto_vram,
            .preset = upd.preset,
            .modes = upd.modes,
            .preload = upd.preload,
            .evict = upd.evict,
        } })) {
            .vram_status => |st| st,
            else => null,
        };
    }

    fn applyVramWorkflowsImpl(ptr: *anyopaque, upd: VramWorkflowsUpdate) ?vram_arbiter.StatusSnapshot {
        return switch (cast(ptr).hub.runControl(.{ .set_vram_workflows = .{
            .preset = upd.preset,
            .rules = upd.rules,
            .replace = upd.replace,
            .reset_learning = upd.reset_learning,
        } })) {
            .vram_status => |st| st,
            else => null,
        };
    }

    fn wantsWatchdogImpl(ptr: *anyopaque, _: bool) bool {
        return cast(ptr).hub.sched.elasticStats() != null;
    }

    fn tickAutoVramImpl(ptr: *anyopaque, _: i64) void {
        const hub = cast(ptr).hub;
        hub.auto_vram_tick_pending.store(true, .release);
        hub.mu.lockUncancelable(hub.io);
        hub.cond.signal(hub.io);
        hub.mu.unlock(hub.io);
    }

    fn metricsStoreImpl(ptr: *anyopaque) ?*metrics.MetricsStore {
        return &cast(ptr).hub.metrics_store;
    }

    fn runEventLoopImpl(ptr: *anyopaque) void {
        cast(ptr).hub.runSchedulerLoop();
    }

    fn stopEventLoopImpl(ptr: *anyopaque) void {
        const hub = cast(ptr).hub;
        hub.stopping.store(true, .release);
        hub.mu.lockUncancelable(hub.io);
        hub.cond.signal(hub.io);
        hub.mu.unlock(hub.io);
    }

    fn runControlImpl(ptr: *anyopaque, op: hub_mod.ControlOp) hub_mod.ControlResult {
        return cast(ptr).hub.runControl(op);
    }

    fn qwen4TokenizerImpl(ptr: *anyopaque) ?*const tokenizer.Tokenizer {
        return &cast(ptr).hub.sched.tok;
    }
} else void;

/// Thin `LlmBackend` adapter for Qwen4 solo `DefaultSession` (`-Dmax-slots=1`).
/// Compiled only when `!scheduler.is_multi_client` so multi-client builds never
/// instantiate `DefaultSession` (`#63`).
pub const SoloSessionAdapter = if (!scheduler.is_multi_client) struct {
    sess: *session.DefaultSession,
    sampling_presets: sampling_presets.PresetOverrides = .{},

    const vtable: LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillDeltaImpl,
        .qwen4Tokenizer = qwen4TokenizerImpl,
    };

    /// Wraps `sess` as a thin `LlmBackend` adapter.
    pub fn init(sess: *session.DefaultSession) @This() {
        return .{ .sess = sess };
    }

    /// Returns the polymorphic `LlmBackend` handle backed by `self`.
    pub fn asLlmBackend(self: *@This()) LlmBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn cast(ptr: *anyopaque) *@This() {
        return @ptrCast(@alignCast(ptr));
    }

    fn modelInfoImpl(ptr: *anyopaque) ModelInfo {
        const self = cast(ptr);
        const max_rows = spec_mod.default.main_model.limits.max_rows;
        const defaults = spec_mod.default.sampling_defaults;
        return .{
            .model_name = self.sess.model_name,
            .max_ctx = session.DefaultSession.maxContext(),
            .mtp_depth = if (max_rows > 1) max_rows - 1 else 0,
            .prefill_chunk = spec_mod.default.prefill_model.limits.max_rows,
            .default_chat_sampling = defaults.thinking,
            .default_chat_sampling_off = defaults.non_thinking,
            .sampling_presets = self.sampling_presets,
        };
    }

    fn capabilitiesImpl(_: *anyopaque) Capabilities {
        return .{
            .vision = false,
            .vqa_score = false,
            .elastic_vram = false,
            .vram_arbiter = false,
            .sessions = false,
            .cache_control = false,
            .concurrent_http = false,
            .native_tool_calls = false,
            .max_slots = 1,
            .cancel_by_request_id = true,
            .judge = true,
        };
    }

    fn telemetryImpl(ptr: *anyopaque) hub_mod.TelemetrySnapshot {
        const self = cast(ptr);
        return .{
            .max_ctx = session.DefaultSession.maxContext(),
            .prefill_rows = spec_mod.default.prefill_model.limits.max_rows,
            .vram_used_mib = self.sess.vram_used_mib,
            .vram_total_mib = self.sess.vram_total_mib,
            .active_slots = 0,
            .max_slots = 1,
            .queued_requests = 0,
            .kv_used_tokens = self.sess.live_tokens.items.len,
            .kv_total_tokens = session.DefaultSession.maxContext(),
            .shared_prefix_pages = 0,
            .aggregate_decode_tps = 0.0,
        };
    }

    fn chatFormatImpl(ptr: *anyopaque, ra: Allocator, req: ChatFormatRequest) EncodeError![]u32 {
        const self = cast(ptr);
        return encodeQwen4Chat(&self.sess.tok, session.DefaultSession.maxContext(), ra, req);
    }

    fn encodeTextImpl(ptr: *anyopaque, ra: Allocator, text: []const u8, add_special: bool) EncodeError![]u32 {
        const self = cast(ptr);
        return encodeQwen4Text(&self.sess.tok, session.DefaultSession.maxContext(), ra, text, add_special);
    }

    fn prefillDeltaImpl(ptr: *anyopaque, req: GenerateRequest, sink: ?StreamSink) common.Error!common.GenerateStats {
        const self = cast(ptr);
        const delta_sink: ?common.DeltaSink = if (sink) |s| s.asDeltaSink() else null;
        return self.sess.generateWithProgress(req.prompt_ids, req.opts, delta_sink, req.progress);
    }

    fn qwen4TokenizerImpl(ptr: *anyopaque) ?*const tokenizer.Tokenizer {
        return &cast(ptr).sess.tok;
    }
} else void;

test {
    _ = @import("llm_backend_test.zig");
}
