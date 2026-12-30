//! Thin `LlmBackend` serving adapter for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! Bridges `glimmer.ServeAdapter` (100% VRAM-resident 52-layer Q4_K engine +
//! optional `DFlash-2` `W=1..16` drafter) and `glimmer.chat` (BPE + ATEM
//! reasoning/tool template & stream parser) into neutrino's shared HTTP/SSE,
//! `DecodePolicy`, `VramArbiter`, and `ModelManagerBackend` plumbing (`<= 450` L).

const std = @import("std");
const log = std.log.scoped(.glimmer_http);
const cuda = @import("cuda");
const l3_cache = @import("l3_cache");
const weights = @import("weights");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const glimmer = @import("glimmer");
const common = @import("common.zig");
const backend_drivers = @import("backend_drivers.zig");
const drivers = @import("glimmer_drivers.zig");
const mm_vision = @import("mm_vision.zig");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");
const vram_arbiter = @import("vram_arbiter.zig");
const llm_backend = @import("llm_backend.zig");
const sampling_presets = @import("sampling_presets.zig");

const Allocator = std.mem.Allocator;

/// Default OpenAI model ID advertised by `/v1/models` and chat responses.
pub const default_model_id = "muse-glimmer-1.5-30b";

/// Errors returned while initializing `GlimmerBackend`.
pub const Error = error{OutOfMemory} || cuda.Error || glimmer.chat.Error || glimmer.serve_adapter.Error;

/// Configuration options for `GlimmerBackend.init`.
pub const InitOptions = struct {
    /// Path to `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.
    gguf_path: []const u8,
    /// Optional path to `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`W=1..16` drafter).
    dflash_path: ?[]const u8 = null,
    /// Optional path to `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (ephemeral `0 MiB` at rest, `#154`).
    mmproj_path: ?[]const u8 = null,
    /// Optional advertised model name override (defaults to `default_model_id`).
    model_name: ?[]const u8 = null,
    /// Context ceiling in tokens (`4096..1_048_576`; auto F16 <= 64k, SealKV-Q4_1 > 64k).
    max_ctx: u32 = 32_768,
    /// Initial dynamic Full-KV pool cap (`<= max_ctx`; grows on demand up to `max_ctx` and reclaims on reset).
    initial_kv_cap: u32 = 65_536,
    /// Explicit global NoPE KV mode (`null` = automatic).
    kv_mode: ?glimmer.KvMode = null,
    /// Keep untied `token_embd.weight` (`~721 MiB`) host-mmap'd instead of VRAM-resident (`0.00 ms` overhead).
    host_token_embd: bool = true,
    /// Batched prefill chunk size (`>= 16`, default `64`).
    max_batch_rows: u32 = glimmer.config.default_prefill_chunk,
    /// Card-wide VRAM ceiling in MiB (derived from card at startup in daemon/standalone mode, `#192`).
    vram_ceiling_mib: u64 = cuda.transfer.fallback_vram_ceiling_mib,
    /// Hard VRAM ceiling in MiB writable via `/v1/vram/policy` (`#192`).
    vram_max_mib: u64 = cuda.transfer.fallback_vram_max_mib,
    /// Enable sovereign `VramArbiter` auto-governance.
    auto_vram: bool = false,
    /// Optional daemon-owned CUDA context (`ModelManagerBackend`, `#148`).
    external_context: ?cuda.Context = null,
    /// Optional daemon-owned `VramArbiter` shared across hot-swapped models & auxiliaries (`#148`).
    external_arbiter: ?*vram_arbiter.VramArbiter = null,
    /// Optional runtime FP16 LoRA adapter path (PEFT dir or GGUF LoRA, `#153`).
    lora_path: ?[]const u8 = null,
    /// User LoRA scale multiplier (`0.0` = bit-exact bypass, `1.0` = nominal, `#153`).
    lora_scale: f32 = 1.0,
    /// LoRA application mode (`auto`, `runtime`, or `loadtime`, `#153`).
    lora_mode: weights.lora.ApplyMode = .auto,
    /// Optional L3 NVMe KV snapshot directory (`--kv-disk-dir`, `#161`).
    kv_disk_dir: ?[]const u8 = null,
    /// Maximum disk footprint in bytes for `kv_disk_dir` (`--kv-disk-max-gib`).
    kv_disk_max_bytes: u64 = 24 * (1 << 30),
    /// Optional daemon-scoped L3 `KeyRing` for streaming `Aegis256` encryption (`#160`).
    kv_key_ring: ?*l3_cache.KeyRing = null,
    /// Optional per-model `.zon` preset sampling overrides (`#169`).
    sampling_presets: sampling_presets.PresetOverrides = .{},
    /// Optional byte-level weight-loading progress hook (`#188`).
    load_progress: ?cuda.transfer.ByteProgressHook = null,
};

/// Live serving backend wrapping `glimmer.ServeAdapter`, `glimmer.GlimmerTokenizer`, and `VramArbiter`.
pub const GlimmerBackend = struct {
    base: backend_drivers.SingleSlotBase,
    tok: glimmer.GlimmerTokenizer,
    adapter: glimmer.ServeAdapter,
    mmproj_path: ?[]u8 = null,
    vision_enc: ?vision.GlimmerVisionEncoder = null,
    vision_cache: mm_vision.VisionEmbdCache,
    force_user_toks: []u32,
    cached_breakdown: glimmer.serve_adapter.AdapterVramBreakdown = .{},
    sampling_presets: sampling_presets.PresetOverrides = .{},

    const vtable: llm_backend.LlmBackend.VTable = .{
        .modelInfo = modelInfoImpl,
        .capabilities = capabilitiesImpl,
        .telemetry = telemetryImpl,
        .vramBreakdown = vramBreakdownImpl,
        .chatFormat = chatFormatImpl,
        .encodeText = encodeTextImpl,
        .prefillDelta = prefillDeltaImpl,
        .arbiter = arbiterImpl,
        .vramStatus = vramStatusImpl,
        .applyVramPolicy = applyVramPolicyImpl,
        .applyVramWorkflows = applyVramWorkflowsImpl,
        .cancelActive = cancelActiveImpl,
        .runControl = runControlImpl,
    };

    /// Initializes CUDA context (or attaches `external_context`), loads the GGUF tokenizer,
    /// target `GlimmerEngine`, and optional `DFlash-2` drafter under `vram_ceiling_mib`.
    pub fn init(gpa: Allocator, io: std.Io, opts: InitOptions) Error!*GlimmerBackend {
        const acquired = try backend_drivers.acquireCudaContext(opts.external_context);
        var ctx = acquired.ctx;
        const owns_ctx = acquired.owns;
        errdefer if (owns_ctx) ctx.destroy() catch |err| log.warn("glimmer ctx destroy failed: {t}", .{err});

        const t0 = std.Io.Clock.awake.now(io).nanoseconds;
        var tok = try glimmer.GlimmerTokenizer.loadFromGgufPath(gpa, io, opts.gguf_path);
        errdefer tok.deinit(gpa);
        const force_user_toks = try tok.encodeForceUserChannel(gpa);
        errdefer gpa.free(force_user_toks);

        var adapter = try glimmer.ServeAdapter.init(gpa, io, opts.gguf_path, .{
            .max_ctx = opts.max_ctx,
            .initial_kv_cap = opts.initial_kv_cap,
            .kv_mode = opts.kv_mode,
            .host_token_embd = opts.host_token_embd,
            .max_batch_rows = opts.max_batch_rows,
            .vram_ceiling_bytes = opts.vram_ceiling_mib * (1 << 20),
            .lora_path = opts.lora_path,
            .lora_scale = opts.lora_scale,
            .lora_mode = opts.lora_mode,
            .load_progress = opts.load_progress,
        }, opts.dflash_path, null);
        errdefer adapter.deinit();

        if (opts.kv_disk_dir) |kd| {
            adapter.attachDiskCacheWithKeyRing(kd, opts.kv_disk_max_bytes, opts.kv_key_ring) catch |err| {
                log.warn("Glimmer L3 disk cache disabled ({s}): {t}", .{ kd, err });
            };
        }

        const name_owned = try gpa.dupe(u8, opts.model_name orelse default_model_id);
        errdefer gpa.free(name_owned);
        const mmproj_owned: ?[]u8 = if (opts.mmproj_path) |mp| try gpa.dupe(u8, mp) else null;
        errdefer if (mmproj_owned) |mp| gpa.free(mp);
        const self = try gpa.create(GlimmerBackend);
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
            .mmproj_path = mmproj_owned,
            .vision_cache = mm_vision.VisionEmbdCache.init(gpa, 128 << 20),
            .force_user_toks = force_user_toks,
            .sampling_presets = opts.sampling_presets,
        };
        if (mmproj_owned != null) self.base.registerEphemeralVision(256 << 20);
        self.refreshCachedStatsLocked();
        self.base.attachMemInfoHook();
        const arb = self.activeArbiter();
        arb.setModelState(self.base.model_name, null);
        arb.setLlmFootprintHook(.{
            .ctx = self,
            .queryFn = llmFootprintHook,
        });

        const t1 = std.Io.Clock.awake.now(io).nanoseconds;
        log.info("Muse-Glimmer ready in {d:.2}s | model={s} ctx={d} dflash_w={d} vision={} | VRAM={d}/{d} MiB", .{
            @as(f64, @floatFromInt(t1 - t0)) / 1.0e9,
            self.base.model_name,
            self.adapter.eng.max_ctx,
            self.adapter.draftDepth(),
            self.mmproj_path != null,
            self.base.cached_vram_used_mib,
            self.base.cached_vram_total_mib,
        });
        return self;
    }

    /// Returns the active `VramArbiter` (daemon-shared if attached, else local).
    pub fn activeArbiter(self: *GlimmerBackend) *vram_arbiter.VramArbiter {
        return self.base.activeArbiter();
    }

    /// Releases GPU engines, tokenizer, CUDA context (when owned), and backend allocation.
    pub fn deinit(self: *GlimmerBackend) void {
        self.base.detachArbiterHooks(false);
        self.base.context.setCurrent() catch |err| log.warn("glimmer deinit setCurrent failed: {t}", .{err});
        self.vision_cache.deinit();
        if (self.vision_enc) |*ve| ve.deinit();
        if (self.mmproj_path) |mp| self.base.gpa.free(mp);
        self.adapter.deinit();
        self.base.gpa.free(self.force_user_toks);
        self.tok.deinit(self.base.gpa);
        const gpa = self.base.gpa;
        self.base.deinitResources("glimmer");
        gpa.destroy(self);
    }

    /// Returns the polymorphic `LlmBackend` view for `serveHttp` and `ModelManagerBackend`.
    pub fn asLlmBackend(self: *GlimmerBackend) llm_backend.LlmBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn cast(ptr: *anyopaque) *GlimmerBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn llmFootprintHook(ctx: *anyopaque) vram_arbiter.LlmFootprint {
        const self = cast(ctx);
        self.base.stats_mu.lockUncancelable(self.base.io);
        const vb = self.cached_breakdown;
        self.base.stats_mu.unlock(self.base.io);
        const kv_bytes = vb.engine.swa_kv_bytes + vb.engine.full_kv_bytes + vb.engine.full_sink_bytes;
        const dense_bytes = vb.engine.weights_bytes + vb.engine.scratch_bytes + vb.dflash_bytes;
        return .{
            .dense_vram_mib = dense_bytes >> 20,
            .kv_vram_mib = kv_bytes >> 20,
        };
    }

    fn refreshCachedStatsLocked(self: *GlimmerBackend) void {
        const vb = self.adapter.vramBreakdown();
        const mem = self.base.sampleCardMem("glimmer");
        self.base.stats_mu.lockUncancelable(self.base.io);
        defer self.base.stats_mu.unlock(self.base.io);
        self.cached_breakdown = vb;
        self.base.cached_kv_used = self.adapter.cachedTokenCount();
        self.base.cached_vram_used_mib = mem.used_mib;
        self.base.cached_vram_total_mib = mem.total_mib;
    }

    fn telemetry(self: *GlimmerBackend) hub_mod.TelemetrySnapshot {
        self.base.stats_mu.lockUncancelable(self.base.io);
        const vb = self.cached_breakdown;
        const kv_used = self.base.cached_kv_used;
        const used_mib = self.base.cached_vram_used_mib;
        const total_mib = self.base.cached_vram_total_mib;
        const dec_tps = self.base.last_decode_tps;
        const pre_tps = self.base.last_prefill_tps;
        self.base.stats_mu.unlock(self.base.io);

        const kv_bytes = vb.engine.swa_kv_bytes + vb.engine.full_kv_bytes + vb.engine.full_sink_bytes;
        const dense_bytes = vb.engine.weights_bytes + vb.engine.scratch_bytes + vb.dflash_bytes;
        const bounds = self.activeArbiter().livePolicyBounds();
        return .{
            .max_ctx = self.adapter.eng.max_ctx,
            .prefill_rows = self.adapter.eng.max_batch_rows,
            .vram_used_mib = used_mib,
            .vram_total_mib = total_mib,
            .active_slots = self.base.active_requests.load(.acquire),
            .max_slots = 1,
            .queued_requests = self.base.queued_requests.load(.acquire),
            .kv_used_tokens = kv_used,
            .kv_total_tokens = self.adapter.eng.max_ctx,
            .aggregate_decode_tps = dec_tps,
            .aggregate_prefill_tps = pre_tps,
            .auto_vram = bounds.auto_vram,
            .vram_ceiling_mib = bounds.ceiling_mib,
            .kv_vram_mib = kv_bytes >> 20,
            .aux = self.activeArbiter().snapshot(),
            .vram_breakdown = .{ .dense_mib = dense_bytes >> 20, .kv_dsa_mib = kv_bytes >> 20, .hot_hit_pct = 100.0 },
        };
    }

    fn modelInfoImpl(ptr: *anyopaque) llm_backend.ModelInfo {
        const self = cast(ptr);
        const defaults = sampling_presets.FamilyDefaults.glimmer;
        return .{
            .model_name = self.base.model_name,
            .max_ctx = self.adapter.eng.max_ctx,
            .mtp_depth = self.adapter.draftDepth(),
            .prefill_chunk = self.adapter.eng.max_batch_rows,
            .default_chat_sampling = defaults.thinking,
            .default_chat_sampling_off = defaults.non_thinking,
            .sampling_presets = self.sampling_presets,
            .default_completion_sampling = .{ .temperature = 0.0, .top_p = 0.95, .top_k = 64, .min_p = 0.0, .seed = 0 },
            .random_seed_when_omitted = true,
        };
    }

    fn capabilitiesImpl(ptr: *anyopaque) llm_backend.Capabilities {
        const self = cast(ptr);
        return .{
            .vision = self.mmproj_path != null,
            .vram_arbiter = true,
            .concurrent_http = true,
            .native_tool_calls = true,
            .cache_control = true,
            .max_slots = 1,
            .cancel_by_request_id = true,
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
        const msgs = try drivers.buildGlimmerMessages(ra, req.raw_messages, req.messages);
        var total_bytes: usize = 0;
        for (msgs) |m| {
            total_bytes += m.content.len + m.reasoning_content.len;
            for (m.tool_calls) |tc| total_bytes += tc.name.len + tc.arguments_json.len;
        }
        if (self.tok.exceedsMaxContextBytes(total_bytes, self.adapter.eng.max_ctx)) return error.ContextExceeded;
        return glimmer.chat.encodeChat(&self.tok, ra, msgs, .{
            .reasoning_effort = glimmer.chat.ReasoningEffort.fromTokenizer(req.reasoning_effort),
            .add_generation_prompt = req.add_generation_prompt,
            .tools = req.tools,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidRole => return error.InvalidRole,
            else => return error.TokenizeFailed,
        };
    }

    fn encodeTextImpl(ptr: *anyopaque, ra: Allocator, text: []const u8, add_special: bool) llm_backend.EncodeError![]u32 {
        const self = cast(ptr);
        if (self.tok.exceedsMaxContextBytes(text.len, self.adapter.eng.max_ctx)) return error.ContextExceeded;
        return self.tok.encodeText(ra, text, add_special) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.TokenizeFailed,
        };
    }

    fn prefillDeltaImpl(ptr: *anyopaque, req: llm_backend.GenerateRequest, sink: ?llm_backend.StreamSink) common.Error!common.GenerateStats {
        const self = cast(ptr);
        var samp_bridge = drivers.initGlimmerSampler(req.opts, &self.tok);
        var live_bridge: drivers.LiveMetricsBridge = .{ .ms = req.live_metrics, .io = self.base.io };
        const is_chat = req.kind == .chat;
        const starts_user = is_chat and req.opts.reasoning_effort == .off;
        const gen_req: glimmer.serve_adapter.GenerateRequest = .{
            .max_tokens = req.opts.max_tokens,
            .special = self.tok.special,
            .is_greedy = req.opts.sampling.isGreedy(),
            .temperature = req.opts.sampling.temperature,
            .sampling_seed = req.opts.sampling.seed,
            .sampler = samp_bridge.asHook(),
            .cancel_flag = req.opts.cancel_flag orelse &self.base.cancel_requested,
            .thinking_budget_tokens = req.opts.thinking_budget_tokens,
            .force_user_channel_tokens = self.force_user_toks,
            .starts_in_user_channel = starts_user,
            .include_entropy = req.opts.include_entropy,
            .progress = if (req.progress) |rp| rp.asDflashHook() else if (req.live_metrics != null) live_bridge.asHook() else null,
            .cache_namespace_hash = req.opts.cache_namespace_hash,
            .cache_ephemeral = req.opts.cache_policy == .ephemeral,
            .cache_pinned = req.opts.cache_policy == .pin,
            .no_disk_cache = req.opts.no_disk_cache,
            .kv_key_id = req.opts.kv_key_id,
        };

        var driver: drivers.StreamDriver = .{
            .gpa = self.base.gpa,
            .tok = &self.tok,
            .sink = sink,
            .is_chat = is_chat,
            .parser = glimmer.AtemStreamParser.init(self.base.gpa, starts_user),
            .stop_matcher = common.StopMatcher.init(req.opts.stop_sequences),
            .loop_det = @import("loop_detector.zig").LoopDetector.init(req.opts.loop_detection),
            .samp = &samp_bridge,
        };
        defer driver.deinit();

        if (!self.base.acquireEngineSlot(req.progress, req.opts.cancel_flag)) {
            return .{ .prompt_tokens = @intCast(req.prompt_ids.len), .stop_reason = .cancelled };
        }
        self.base.cancel_requested.store(false, .release);
        defer self.base.releaseEngineSlot();

        try self.base.context.setCurrent();

        var vis_lease: ?vram_arbiter.Lease = null;
        var expanded_prompt: ?[]u32 = null;
        defer if (expanded_prompt) |ep| self.base.gpa.free(ep);
        var flat_embeds: ?[]f32 = null;
        defer if (flat_embeds) |fe| self.base.gpa.free(fe);
        var eff_prompt: []const u32 = req.prompt_ids;
        var image_counts_owned: ?[]usize = null;
        defer if (image_counts_owned) |buf| self.base.gpa.free(buf);
        var eff_gen_req = gen_req;

        if (req.raw_images.len > 0) {
            const mp = self.mmproj_path orelse return error.CallbackFailed;
            // Reject placeholder/image count mismatches before spending GPU time (`#194`).
            const patch_id = self.tok.special.patch;
            var placeholders: usize = 0;
            for (req.prompt_ids) |tid| {
                if (tid == patch_id) placeholders += 1;
            }
            if (placeholders != req.raw_images.len) return error.ImageCountMismatch;

            const Slot = struct { nx: u32 = 0, ny: u32 = 0, embd: []const f32 = &.{}, owned: bool = false };
            const hashes = try self.base.gpa.alloc(u64, req.raw_images.len);
            defer self.base.gpa.free(hashes);
            const slots = try self.base.gpa.alloc(Slot, req.raw_images.len);
            defer {
                for (slots) |s| if (s.owned) self.base.gpa.free(s.embd);
                self.base.gpa.free(slots);
            }
            @memset(slots, .{});

            var miss_indices: std.ArrayList(usize) = .empty;
            defer miss_indices.deinit(self.base.gpa);
            var miss_imgs: std.ArrayList(vision.RgbImage) = .empty;
            defer miss_imgs.deinit(self.base.gpa);
            for (req.raw_images, 0..) |rgb, i| {
                const h = mm_vision.hashRgbImage(rgb);
                hashes[i] = h;
                if (self.vision_cache.lookup(h)) |hit| {
                    slots[i] = .{ .nx = hit.nx, .ny = hit.ny, .embd = try self.base.gpa.dupe(f32, hit.embd), .owned = true };
                } else {
                    try miss_indices.append(self.base.gpa, i);
                    try miss_imgs.append(self.base.gpa, rgb);
                }
            }

            if (miss_imgs.items.len > 0) {
                const est_bytes = vision.GlimmerVisionEncoder.estimateVramBytes(miss_imgs.items);
                const room_hook = if (req.progress) |rp| rp.asRoomHook() else null;
                const lease = self.activeArbiter().acquireWithRoom(.vision, est_bytes, self.base.nowMs(), room_hook);
                if (!lease.granted) return error.VramLimitExceeded;
                vis_lease = lease;
                defer if (vis_lease) |l| {
                    self.activeArbiter().release(l, false, self.base.nowMs());
                    vis_lease = null;
                };

                if (self.vision_enc == null) {
                    self.vision_enc = vision.GlimmerVisionEncoder.open(
                        self.base.gpa,
                        self.base.io,
                        mp,
                        self.base.liveCeilingMib() << 20,
                    ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.CallbackFailed;
                }
                const ve = &self.vision_enc.?;
                ve.vram_ceiling_bytes = self.base.liveCeilingMib() << 20;
                const vis_prog: ?vision.VisionProgressHook = if (req.progress) |rp| .{
                    .ctx = rp,
                    .onProgressFn = rp.asVisionHook().onProgressFn,
                } else null;
                const encoded = ve.encodeBatchWithProgress(self.base.gpa, miss_imgs.items, self.adapter.eng.stream, null, vis_prog) catch |err| {
                    if (err == error.VramLimitExceeded) {
                        const ceil_mib = ve.vram_ceiling_bytes >> 20;
                        const used_mib: u64 = if (cuda.transfer.usedVramBytes()) |u| (u >> 20) else |_| self.activeArbiter().statusSnapshot().card_used_mib;
                        self.activeArbiter().recordShortage((est_bytes + (1 << 20) - 1) >> 20, ceil_mib -| used_mib);
                        return error.VramLimitExceeded;
                    }
                    return if (err == error.OutOfMemory) error.OutOfMemory else error.CallbackFailed;
                };
                defer {
                    for (encoded) |*img| img.deinit(self.base.gpa);
                    self.base.gpa.free(encoded);
                }
                for (encoded, miss_indices.items) |img, dst_i| {
                    self.vision_cache.insert(hashes[dst_i], img.nx, img.ny, img.embd);
                    slots[dst_i] = .{ .nx = img.nx, .ny = img.ny, .embd = try self.base.gpa.dupe(f32, img.embd), .owned = true };
                }
            }

            // Expand each `<|patch|>` (200_092) token to `img.nTokens()` copies & flatten embeddings.
            const counts = try self.base.gpa.alloc(usize, slots.len);
            errdefer self.base.gpa.free(counts);
            var total_img_toks: usize = 0;
            for (slots, 0..) |s, i| {
                const nt: usize = @as(usize, s.nx) * @as(usize, s.ny);
                counts[i] = nt;
                total_img_toks += nt;
            }
            var exp_list: std.ArrayList(u32) = .empty;
            errdefer exp_list.deinit(self.base.gpa);
            try exp_list.ensureTotalCapacity(self.base.gpa, req.prompt_ids.len + total_img_toks);
            var img_idx: usize = 0;
            for (req.prompt_ids) |tid| {
                if (tid == patch_id and img_idx < slots.len) {
                    try exp_list.appendNTimes(self.base.gpa, patch_id, counts[img_idx]);
                    img_idx += 1;
                } else {
                    try exp_list.append(self.base.gpa, tid);
                }
            }
            expanded_prompt = try exp_list.toOwnedSlice(self.base.gpa);
            if (expanded_prompt.?.len >= self.adapter.eng.max_ctx) return error.ContextExceeded;

            const d_h: usize = self.adapter.eng.cfg.hidden_size;
            const fe = try self.base.gpa.alloc(f32, total_img_toks * d_h);
            var cur: usize = 0;
            for (slots, counts) |s, nt| {
                const n_f = nt * d_h;
                @memcpy(fe[cur .. cur + n_f], s.embd[0..n_f]);
                cur += n_f;
            }
            flat_embeds = fe;
            image_counts_owned = counts;
            eff_prompt = expanded_prompt.?;
            eff_gen_req.image_embeds = fe;
            eff_gen_req.image_token_counts = counts;
            eff_gen_req.image_token_id = patch_id;
        }

        if (is_chat) {
            const shared_len = glimmer.chat.findAtemSharedPrefixLen(&self.tok, eff_prompt);
            eff_gen_req.shared_prefix_len = @intCast(@min(shared_len, std.math.maxInt(u32)));
        }

        const res = self.adapter.generate(eff_prompt, eff_gen_req, driver.asTokenSink()) catch |err| {
            if (cuda.toPoisonError(err)) |pe| return pe;
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.EmptyPrompt => error.EmptyPrompt,
                error.ContextExceeded, error.ContextFull => error.ContextExceeded,
                else => error.CallbackFailed,
            };
        };
        driver.finish() catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.CallbackFailed;

        self.refreshCachedStatsLocked();
        self.base.recordTps(res.tok_per_sec, res.prompt_per_second, false);

        const cancelled = if (gen_req.cancel_flag) |cf| cf.load(.acquire) else false;
        const budget_hit = if (req.opts.thinking_budget_tokens) |b| b > 0 and res.thinking_tokens >= b else false;
        const is_length = res.hit_length or driver.loop_hit != null;
        const stop_reason = backend_drivers.resolveStopReason(driver.loop_hit, cancelled, driver.stop_matcher.matched, res.hit_length);

        return .{
            .prompt_tokens = res.prompt_tokens,
            .cached_tokens = res.cached_tokens,
            .completion_tokens = res.completion_tokens,
            .thinking_tokens = res.thinking_tokens,
            .ttft_ms = res.ttft_ms,
            .prompt_per_second = res.prompt_per_second,
            .decode_ms = res.decode_ms,
            .tok_per_sec = res.tok_per_sec,
            .mtp_drafted = res.dflash_drafted,
            .mtp_accepted = res.dflash_accepted,
            .finish_reason = if (is_length) .length else .stop,
            .stop_reason = stop_reason,
            .thinking_budget_hit = budget_hit,
            .loop_metrics = driver.loop_hit,
            .first_step_entropy = res.first_step_entropy,
            .mean_entropy = res.mean_entropy,
        };
    }

    fn arbiterImpl(ptr: *anyopaque) ?*vram_arbiter.VramArbiter {
        return cast(ptr).activeArbiter();
    }
    fn vramStatusImpl(ptr: *anyopaque) ?vram_arbiter.StatusSnapshot {
        return cast(ptr).activeArbiter().statusSnapshot();
    }
    fn applyVramPolicyImpl(ptr: *anyopaque, upd: llm_backend.VramPolicyUpdate) ?vram_arbiter.StatusSnapshot {
        const self = cast(ptr);
        const st = self.base.applyVramPolicy(upd);
        if (upd.ceiling_mib != null) {
            self.adapter.eng.vram_ceiling_bytes = self.base.liveCeilingMib() << 20;
        }
        return st;
    }
    fn applyVramWorkflowsImpl(ptr: *anyopaque, upd: llm_backend.VramWorkflowsUpdate) ?vram_arbiter.StatusSnapshot {
        return cast(ptr).base.applyVramWorkflows(upd);
    }
    fn cancelActiveImpl(ptr: *anyopaque) bool {
        return cast(ptr).base.cancelActive();
    }

    fn runControlImpl(ptr: *anyopaque, op: hub_mod.ControlOp) hub_mod.ControlResult {
        const self = cast(ptr);
        self.base.engine_mu.lockUncancelable(self.base.io);
        defer self.base.engine_mu.unlock(self.base.io);

        return switch (op) {
            .get_cache_stats => .{
                .cache_stats = .{
                    .radix = .{
                        .cached_pages = @intCast((self.adapter.shared_prefixes.totalTokens() + 63) / 64),
                        .pinned_pages = @intCast((self.adapter.shared_prefixes.pinnedTokens() + 63) / 64),
                        .checkpoints = self.adapter.shared_prefixes.count(),
                        .checkpoint_bytes = self.adapter.shared_prefixes.totalBytes(),
                        .max_checkpoint_bytes = self.adapter.shared_prefixes.max_host_bytes,
                    },
                    .disk = if (self.adapter.disk_cache) |dc| dc.stats() else .{},
                },
            },
            .evict_cache_namespace => |ns_hash| blk: {
                self.base.context.setCurrent() catch |err| log.warn("glimmer evict_cache_namespace setCurrent failed: {t}", .{err});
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
                self.base.context.setCurrent() catch |err| log.warn("glimmer pin_cache_namespace setCurrent failed: {t}", .{err});
                const ram_upd = self.adapter.pinNamespace(p.ns_hash, p.pinned);
                const disk_upd: u32 = if (self.adapter.disk_cache) |dc| dc.pinNamespace(p.ns_hash, p.pinned) else 0;
                break :blk .{ .cache_pinned = .{ .ram_nodes_updated = ram_upd, .disk_blocks_updated = disk_upd } };
            },
            .unlock_cache_key => |kid_hash| blk: {
                const unlocked: u32 = if (self.adapter.disk_cache) |dc| (dc.unlockKey(kid_hash) catch 0) else 0;
                break :blk .{ .cache_key_unlocked = unlocked };
            },
            .lock_cache_key => |kid_hash| blk: {
                const dropped: u32 = if (self.adapter.disk_cache) |dc| dc.lockKey(kid_hash) else 0;
                break :blk .{ .cache_key_locked = dropped };
            },
            else => .none,
        };
    }
};

test "GlimmerBackend message conversion preserves roles, tool calls, and tool_call_id" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tc_arr = [_]openai.ToolCallJson{.{
        .id = "call_42",
        .type = "function",
        .function = .{ .name = "lookup", .arguments = .{ .string = "{\"q\":\"zig\"}" } },
    }};
    const raw = [_]openai.MessageJson{
        .{ .role = "user", .content = .{ .string = "hi" } },
        .{ .role = "assistant", .reasoning_content = "thinking", .tool_calls = &tc_arr },
        .{ .role = "tool", .tool_call_id = "call_42", .content = .{ .string = "ok" } },
    };
    const ext = [_]tokenizer.ChatMessage{
        .{ .role = "user", .content = "hi" },
        .{ .role = "assistant", .content = "" },
        .{ .role = "tool", .content = "ok" },
    };
    const msgs = try drivers.buildGlimmerMessages(arena.allocator(), &raw, &ext);
    try std.testing.expectEqual(@as(usize, 3), msgs.len);
    try std.testing.expectEqualStrings("thinking", msgs[1].reasoning_content);
    try std.testing.expectEqualStrings("lookup", msgs[1].tool_calls[0].name);
    try std.testing.expectEqualStrings("call_42", msgs[2].tool_call_id.?);
}
