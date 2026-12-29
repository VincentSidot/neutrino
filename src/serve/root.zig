//! Serving layer for neutrino: token sampling, stateful single-client and
//! continuous-batching inference sessions, and the OpenAI-compatible HTTP/SSE server.

/// Shared ZON/JSON config file I/O, tilde expansion, and validation (`#165`).
pub const config_io = @import("config_io.zig");
/// Declarative per-model image configuration (paths, steps/guidance limits, Base discovery, `#187`).
pub const image_config = @import("image_config.zig");
/// Configuration loader (`--config <path>` ZON/JSON + CLI overrides, `#81`).
pub const config = @import("config.zig");
/// Split daemon + per-model `models.d/*.zon` configuration loader (`#147`).
pub const daemon_config = @import("daemon_config.zig");
/// Zero-allocation structured logger & runtime `NEUTRINO_LOG` filter (`#103`).
pub const log = @import("log.zig");
/// Comptime serving specifications decoupling `src/serve/` from concrete models (`#30`).
pub const spec = @import("spec.zig");
/// Shared serving primitives (options/stats, `StopMatcher`, `PleSource`, `NgramIndex`, weight arena loader).
pub const common = @import("common.zig");
/// Token sampling (greedy, top-k/top-p, exact speculative rejection).
pub const sampler = @import("sampler.zig");
/// 3-level sampling preset resolution (request > preset .zon > model-family x reasoning_effort, `#169`).
pub const sampling_presets = @import("sampling_presets.zig");
/// Per-model `defaults` summary published on `GET /v1/models` (`#173`).
pub const model_defaults = @import("model_defaults.zig");
/// Opt-in Approximate Speculative Decoding (regret-gated suffix reuse on MTP, `#93`).
pub const asd = @import("asd.zig");
/// Opt-in training-free LaTER latent-then-explicit test-time reasoning (`#99`).
pub const later = @import("later.zig");
/// Exact token-ID radix tree & host-RAM checkpoint pool for hybrid prefix caching.
pub const prefix_cache = @import("prefix_cache.zig");
/// Physical 64-token page allocator and Copy-on-Write radix tree for paged multi-client inference.
pub const page_cache = @import("page_cache.zig");
/// GateSight DeltaNet-gate-guided KV eviction for 2-tier 1M ctx QSA hot pools (`#98`).
pub const gatesight = @import("gatesight.zig");
/// L3 Disk Cold Store: content-addressed Merkle CoW KV + snapshot cache (`#68`).
pub const disk_cache = @import("disk_cache.zig");
/// Shared L3 NVMe KV cold store & streaming AEAD encryption (`#160`, `#161`).
pub const l3_cache = @import("l3_cache");
/// Elastic MoE expert VRAM slabs, zero-copy pinned mirror, and adaptive auto cache (`#22`).
pub const elastic_moe = @import("elastic_moe.zig");
/// Hybrid GPU hot-cache + CPU AVX2 cold-expert MoE execution pool (`#117`).
pub const cpu_moe_pool = @import("cpu_moe_pool.zig");
/// Predictive Markov + workflow transition graph for `VramArbiter v2` (`#88`).
pub const vram_predictor = @import("vram_predictor.zig");
/// Shared telemetry, hook, and residency types for `VramArbiter v2` (`#88`, `#174`).
pub const vram_types = @import("vram_types.zig");
/// Unified auxiliary GPU VRAM residency manager (`VramArbiter v2`, `#72`, `#88`).
pub const vram_arbiter = @import("vram_arbiter.zig");
/// Fixed-size VRAM transition event ring & `GET /v1/vram/events` SSE handler (`#174`).
pub const vram_events = @import("vram_events.zig");
/// Dedicated background CUDA `copy_stream` DMA worker (`#88` Lot 3.4).
pub const vram_dma_worker = @import("vram_dma_worker.zig");
/// OpenAI-compatible `/v1/audio/*` HTTP handlers (`#72`).
pub const audio_http = @import("audio_http.zig");
/// OpenAI-compatible `/v1/images/*` HTTP handlers (`#83`, `#170`, `#176`, `#177`).
pub const image_http = @import("image_http.zig");
/// Cached Image LoRA catalog, metadata/thumbnail extractor, and pre-GPU validator (`#176`).
pub const lora_catalog = @import("lora_catalog.zig");
/// SSE streaming progress and cancellation bridge for `/v1/images/*` (`#170`).
pub const image_sse = @import("image_sse.zig");
/// Native 1-pass `VQAScore` `/v1/vision/score` HTTP handler (`#113`).
pub const vision_http = @import("vision_http.zig");
/// Content-addressed host-RAM media store & `/v1/media` HTTP handlers (`#159`).
pub const media_store = @import("media_store.zig");
/// OpenAI-compatible `/v1/embeddings` and `/v1/rerank` HTTP handlers (`#145`).
pub const rag_http = @import("rag_http.zig");
/// Fast CPU indirect prompt-injection `/v1/guard/scan` HTTP handler (`#142`).
pub const guard_http = @import("guard_http.zig");
/// Per-request `X-Request-Id` cancellation registry (`#141`).
pub const cancel_registry = @import("cancel_registry.zig");
/// Stateless 1-pass calibrated decision judge (`POST /v1/judge`, `#141`).
pub const judge_http = @import("judge_http.zig");
/// Sampler-level `response_format` (`json_object` / `json_schema`) logit mask (`#143`).
pub const json_schema_mask = @import("json_schema_mask.zig");
/// Unified per-request decode policy (sampler + tool mask + JSON schema + MTP boundary).
pub const decode_policy = @import("decode_policy.zig");
/// Zero-allocation streaming repetition-loop detector & explicit stop_reason contract (`#156`).
pub const loop_detector = @import("loop_detector.zig");
/// Zero-PTX-diff DFlash-2 target-model tap hooks for Qwen4-35B-A3B (`#151`).
pub const dflash_hooks = @import("dflash_hooks.zig");
/// Iteration-level continuous batching scheduler with chunked prefill and CoW radix pages.
pub const scheduler = @import("scheduler.zig");
/// Stateful single-client streaming session parameterized over `ServeSpec` (`#91`).
pub const session = @import("session.zig");
/// OpenAI-compatible tool calling formatter & streaming parser (`#42`).
pub const tool_call = @import("tool_call.zig");
/// Dynamic `allowed_tools` / `tool_mode` sampler logit masking (`#70`).
pub const tool_mask = @import("tool_mask.zig");
/// Per-request lifecycle progress tracking, lock-free multi-request telemetry, and SSE framing (`#188`).
pub const progress = @import("progress.zig");
/// In-memory live metrics ring buffer & JSON telemetry (`#43`).
pub const metrics = @import("metrics.zig");
/// OpenAI wire types, multimodal content extraction, and JSON/SSE formatters.
pub const openai = @import("openai.zig");
/// Multi-client HTTP-to-GPU coordinator (`MultiClientHub`) and Auto-VRAM guard.
pub const hub = @import("hub.zig");
/// Shared HTTP transport, security validators, and JSON/SSE error framing (`#89`).
pub const http_transport = @import("http_transport.zig");
/// Thin host-side `LlmBackend` vtable unifying HTTP/SSE, `VramArbiter`, and multimodal hooks (`#126`).
pub const llm_backend = @import("llm_backend.zig");
/// `LlmBackend` serving adapter for NemoChonk-Nano-95B-A7B (`#121`, `#126`).
pub const nemochonk_backend = @import("nemochonk_backend.zig");
/// `LlmBackend` serving adapter for Muse-Glimmer-1.5-30B (`#152`).
pub const glimmer_backend = @import("glimmer_backend.zig");
/// Dynamic multi-model lifecycle manager for `--daemon` hot load/unload/swap (`#148`).
pub const model_manager = @import("model_manager.zig");
/// OpenAI-compatible HTTP/1.1 + SSE server.
pub const http = @import("http.zig");

test {
    _ = config_io;
    _ = image_config;
    _ = config;
    _ = daemon_config;
    _ = model_manager;
    _ = @import("model_manager_test.zig");
    _ = log;
    _ = common;
    _ = sampler;
    _ = sampling_presets;
    _ = model_defaults;
    _ = progress;
    _ = @import("progress_test.zig");
    _ = asd;
    _ = later;
    _ = prefix_cache;
    _ = page_cache;
    _ = gatesight;
    _ = disk_cache;
    _ = elastic_moe;
    _ = cpu_moe_pool;
    _ = vram_predictor;
    _ = vram_arbiter;
    _ = vram_events;
    _ = vram_dma_worker;
    _ = @import("vram_arbiter_test.zig");
    _ = audio_http;
    _ = image_http;
    _ = @import("image_errors.zig");
    _ = lora_catalog;
    _ = @import("image_http_test.zig");
    _ = image_sse;
    _ = vision_http;
    _ = media_store;
    _ = rag_http;
    _ = guard_http;
    _ = cancel_registry;
    _ = judge_http;
    _ = json_schema_mask;
    _ = decode_policy;
    _ = loop_detector;
    _ = @import("nemochonk_vision.zig");
    _ = http_transport;
    _ = dflash_hooks;
    _ = scheduler;
    _ = session;
    _ = tool_call;
    _ = tool_mask;
    _ = metrics;
    _ = openai;
    _ = hub;
    _ = llm_backend;
    _ = nemochonk_backend;
    _ = glimmer_backend;
    _ = http;
    _ = @import("qa_test.zig");
}
