//! Unified OpenAI `/v1/chat/completions` and `/v1/completions` HTTP + SSE
//! handlers routed through `LlmBackend` (`#89`, `#126`).

const std = @import("std");
const log = std.log.scoped(.http);
const l3_cache = @import("l3_cache");
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const common = @import("common.zig");
const sampler = @import("sampler.zig");
const sampling_presets = @import("sampling_presets.zig");
const page_cache = @import("page_cache.zig");
const disk_cache = @import("disk_cache.zig");
const tool_call = @import("tool_call.zig");
const metrics = @import("metrics.zig");
const progress = @import("progress.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");
const transport = @import("http_transport.zig");
const cancel_registry = @import("cancel_registry.zig");
const json_schema_mask = @import("json_schema_mask.zig");
const llm_backend = @import("llm_backend.zig");
const media_store_mod = @import("media_store.zig");

const Allocator = std.mem.Allocator;
const Config = hub_mod.Config;
const LlmBackend = llm_backend.LlmBackend;

fn resolveSeed(io: std.Io, info: llm_backend.ModelInfo, default_seed: u64, seed_opt: ?u64) u64 {
    return seed_opt orelse if (info.random_seed_when_omitted)
        @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(io, .real).toNanoseconds())))
    else
        default_seed;
}

/// Resolves 3-level `/v1/chat/completions` sampling parameters (`#169`):
/// `HTTP request > preset .zon override > model-family x reasoning_effort default`.
pub fn resolveChatSampling(
    io: std.Io,
    info: llm_backend.ModelInfo,
    config: Config,
    effort: tokenizer.ReasoningEffort,
    request: sampling_presets.SamplingOverride,
    seed_opt: ?u64,
) sampler.Params {
    const family_defaults = info.chatSamplingDefaults();
    const presets = config.sampling_presets.merge(info.sampling_presets);
    const seed = resolveSeed(io, info, family_defaults.forEffort(effort).seed, seed_opt);
    return sampling_presets.resolveChat(family_defaults, presets, effort, request, seed);
}

/// Resolves `/v1/completions` sampling parameters (`HTTP request > preset .sampling > completion default`).
pub fn resolveCompletionSampling(
    io: std.Io,
    info: llm_backend.ModelInfo,
    config: Config,
    request: sampling_presets.SamplingOverride,
    seed_opt: ?u64,
) sampler.Params {
    const presets = config.sampling_presets.merge(info.sampling_presets);
    const seed = resolveSeed(io, info, info.default_completion_sampling.seed, seed_opt);
    return sampling_presets.resolveCompletion(info.default_completion_sampling, presets.base, request, seed);
}

const KvKeyCheck = enum { ok, missing, strict_locked, invalid };

fn checkRequestKvKey(config: Config, no_disk_cache: bool, kv_key_id: ?[]const u8, strict: bool) KvKeyCheck {
    const raw = kv_key_id orelse return .ok;
    if (raw.len == 0) return .ok;
    if (!l3_cache.crypto.isValidKeyId(raw)) return .invalid;
    if (no_disk_cache) return .ok;
    const have_key = if (config.kv_key_ring) |ring| blk: {
        if (ring.getById(raw)) |rk_val| {
            var rk = rk_val;
            rk.wipe();
            break :blk true;
        }
        break :blk false;
    } else false;
    if (have_key) return .ok;
    return if (strict) .strict_locked else .missing;
}

fn respondModelAcquireError(
    req: *std.http.Server.Request,
    backend: LlmBackend,
    err: llm_backend.ModelOpError,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnknownModel => try transport.respondError(req, .not_found, "unknown model"),
        error.NoModelLoaded => try transport.respondError(req, .service_unavailable, "no model loaded (use POST /v1/models/load)"),
        error.ModelBusy => try transport.respondError(req, .conflict, "model swap blocked by active requests"),
        error.LoadFailed => try transport.respondError(req, .internal_server_error, "failed to load requested model"),
        error.VramLimitExceeded => {
            var msg_buf: [320]u8 = undefined;
            const msg = if (backend.lastVramLoadRefusal()) |ref| ref.formatMessage(&msg_buf) else "model cannot fit under the current VRAM limit";
            try transport.respondError(req, .insufficient_storage, msg);
        },
        error.CudaContextPoisoned => try transport.respondError(req, .internal_server_error, "cuda_context_poisoned: GPU context faulted; daemon restart required"),
    }
}

fn writeModelAcquireSseErrorAndEnd(
    bw: *std.http.BodyWriter,
    backend: LlmBackend,
    err: llm_backend.ModelOpError,
) std.Io.Writer.Error!void {
    if (err == error.VramLimitExceeded) {
        var msg_buf: [320]u8 = undefined;
        const msg = if (backend.lastVramLoadRefusal()) |ref| ref.formatMessage(&msg_buf) else "model cannot fit under the current VRAM limit";
        return transport.writeSseErrorMessageAndEnd(bw, msg);
    }
    return transport.writeSseErrorAndEnd(bw, err);
}

/// Handles `POST /v1/chat/completions` (streaming SSE and non-streaming JSON,
/// multimodal `image_url`, reasoning split, and OpenAI tool calling) for any
/// `LlmBackend` (`#126`).
pub fn handleChatCompletions(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    req_id: u64,
    stream_fd: std.posix.fd_t,
    cancel_reg: ?*cancel_registry.CancelRegistry,
    media_store: ?*media_store_mod.MediaStore,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    // Capture optional cache, tool-mode & X-Request-Id headers before reading body (readerExpectContinue invalidates head strings).
    var hdr_policy_buf: [32]u8 = undefined;
    const hdr_policy = transport.copyRequestHeader(req, "x-neutrino-cache-policy", &hdr_policy_buf);
    var hdr_ns_buf: [128]u8 = undefined;
    const hdr_ns = transport.copyRequestHeader(req, "x-neutrino-namespace", &hdr_ns_buf) orelse
        transport.copyRequestHeader(req, "x-session-key", &hdr_ns_buf);
    var hdr_tool_mode_buf: [16]u8 = undefined;
    const hdr_tool_mode = transport.copyRequestHeader(req, "x-neutrino-tool-mode", &hdr_tool_mode_buf);
    var hdr_req_id_buf: [cancel_registry.max_id_len]u8 = undefined;
    const hdr_client_req_id = transport.copyRequestHeader(req, "x-request-id", &hdr_req_id_buf);

    var req_arena = std.heap.ArenaAllocator.init(gpa);
    defer req_arena.deinit();
    const ra = req_arena.allocator();

    const body = (try transport.readBodyOr413(ra, req, false)) orelse return;

    const parsed = std.json.parseFromSlice(openai.ChatRequest, ra, body, .{
        .ignore_unknown_fields = true,
    }) catch {
        try transport.respondError(req, .bad_request, "invalid JSON payload");
        return;
    };
    const payload = parsed.value;

    if (payload.messages.len == 0) {
        try transport.respondError(req, .bad_request, "messages must not be empty");
        return;
    }

    const is_stream = payload.stream orelse false;
    const include_progress = is_stream and openai.wantsStreamProgress(payload.stream_options);

    // Pre-validate model target before opening an early SSE stream so unknown/unloaded errors return 404/503 JSON.
    const model_target = backend.checkModelTarget(payload.model) catch |err| {
        try respondModelAcquireError(req, backend, err);
        return;
    };

    var stop_buf: [openai.max_stop_sequences][]const u8 = undefined;
    const stop_seqs = openai.extractStopSequences(payload.stop, &stop_buf);

    const raw_policy = payload.cache_policy orelse hdr_policy;
    const cache_policy: page_cache.CachePolicy = if (raw_policy) |rp|
        page_cache.CachePolicy.parse(rp) orelse {
            try transport.respondError(req, .bad_request, "invalid cache_policy (expected: normal, ephemeral, pin)");
            return;
        }
    else
        .normal;
    const cache_ns_hash = disk_cache.hashNamespace(payload.cache_namespace orelse payload.session_key orelse hdr_ns);
    const no_disk_cache = payload.no_disk_cache orelse false;
    const kv_key_strict = payload.kv_key_strict orelse false;
    const kv_key_status = checkRequestKvKey(config, no_disk_cache, payload.kv_key_id, kv_key_strict);
    switch (kv_key_status) {
        .invalid => {
            try transport.respondError(req, .bad_request, "invalid kv_key_id (expected 1..64 ASCII [a-zA-Z0-9._:-])");
            return;
        },
        .strict_locked => {
            try transport.respondError(req, .locked, "kv_key_locked: requested L3 kv_key_id is not loaded");
            return;
        },
        .ok, .missing => {},
    }
    const kv_key_missing = (kv_key_status == .missing);

    const tool_ctrl = openai.resolveToolControl(ra, payload, hdr_tool_mode) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidToolMode => {
            try transport.respondError(req, .bad_request, "invalid tool_mode or tool_choice (expected: auto, none, required)");
            return;
        },
    };
    const compiled_schema = json_schema_mask.compileResponseFormat(ra, payload.response_format) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try transport.respondError(req, .bad_request, "invalid response_format or unsupported json_schema");
            return;
        },
    };

    // Raw decoded RGB pixel buffers stay on `gpa` because `MultiClientHub.generate`
    // may transfer ownership of `img.pixels` to the GPU scheduler thread.
    var raw_images: std.ArrayList(vision.RgbImage) = .empty;
    defer {
        for (raw_images.items) |*img| {
            if (img.pixels.len > 0) img.deinit(gpa);
        }
        raw_images.deinit(gpa);
    }

    var built = openai.buildChatMessagesWithMedia(gpa, io, payload.messages, &raw_images, media_store) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MediaNotFound => {
            try media_store_mod.respondCodedError(req, .bad_request, "media_not_found", "media handle not found (re-upload via POST /v1/media)");
            return;
        },
        error.InvalidMediaUri => {
            try media_store_mod.respondCodedError(req, .bad_request, "invalid_media_uri", "invalid neutrino://media/<sha256> URI (expected 64 hex chars)");
            return;
        },
        else => {
            try transport.respondError(req, .bad_request, "invalid or unsupported image in image_url (supported: neutrino://media/<sha256>, base64 PNG, baseline JPEG, BMP, PPM)");
            return;
        },
    };
    defer built.deinit(gpa);

    var local_cancel_flag = std.atomic.Value(bool).init(false);
    var fallback_id_buf: [32]u8 = undefined;
    const eff_req_id = hdr_client_req_id orelse (std.mem.print(&fallback_id_buf, "req-{d}", .{req_id}) catch "");
    const cancel_handle = if (cancel_reg) |reg| reg.register(io, eff_req_id, &local_cancel_flag) else null;
    defer if (cancel_reg) |reg| reg.unregister(io, cancel_handle);
    var disconnect_watcher = transport.PeerDisconnectWatcher.start(stream_fd, &local_cancel_flag);
    defer disconnect_watcher.stop();

    const created: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), std.time.ns_per_s));
    var req_prog = mstore.beginRequest(req_id, null);
    defer req_prog.deinit();

    // Open SSE early ONLY when `include_progress: true` and the model needs to load/swap (#188).
    var stream_buf: [4096]u8 = undefined;
    var bw_storage: ?std.http.BodyWriter = null;
    var prog_sink: SseProgressSink = .{
        .gpa = gpa,
        .io = io,
        .bw = null,
        .model = switch (model_target) {
            .ready => |m| m,
            .needs_load => |m| m,
        },
        .req_id = req_id,
        .created = created,
        .is_chat = true,
        .socket_fd = if (stream_fd >= 0) stream_fd else null,
        .cancel_flag = if (cancel_reg != null or stream_fd >= 0) &local_cancel_flag else null,
    };
    if (include_progress and model_target == .needs_load) {
        bw_storage = try req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = if (kv_key_missing) &transport.sse_headers_kv_missing else &transport.sse_headers,
            },
        });
        prog_sink.bw = &bw_storage.?;
        req_prog.setSink(prog_sink.asSink());
    }
    defer req_prog.setSink(null);

    const model_lease = backend.ensureModelLoadedWithProgress(payload.model, &req_prog) catch |err| {
        req_prog.setSink(null);
        if (bw_storage) |*ebw| {
            writeModelAcquireSseErrorAndEnd(ebw, backend, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        }
        try respondModelAcquireError(req, backend, err);
        return;
    };
    defer model_lease.release();

    if (raw_images.items.len > 0 and !backend.hasVision()) {
        req_prog.setSink(null);
        if (bw_storage) |*ebw| {
            transport.writeSseErrorAndEnd(ebw, error.VisionNotConfigured) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        }
        try transport.respondError(req, .bad_request, "vision input requires starting neutrino-serve with --mmproj <mmproj.gguf>");
        return;
    }

    const info = backend.modelInfo();
    const caps = backend.capabilities();
    prog_sink.model = info.model_name;
    const has_tools = openai.toolsEnabled(payload);
    const default_effort = info.default_reasoning_effort orelse config.default_reasoning_effort;
    const effort = openai.resolveReasoningEffort(payload, default_effort);

    const prompt_ids = backend.chatFormat(ra, .{
        .raw_messages = payload.messages,
        .messages = built.msgs,
        .tools = if (has_tools) payload.tools else null,
        .reasoning_effort = effort,
        .add_generation_prompt = true,
    }) catch |err| {
        req_prog.setSink(null);
        if (bw_storage) |*ebw| {
            transport.writeSseErrorAndEnd(ebw, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        }
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.ContextExceeded => try transport.respondError(req, .bad_request, "prompt exceeds max_ctx"),
            error.InvalidRole => try transport.respondError(req, .bad_request, "unsupported message role for this chat template"),
            error.UnsupportedTools => try transport.respondError(req, .bad_request, "tools are not supported by this model's chat template"),
            error.TokenizeFailed => try transport.respondError(req, .bad_request, "failed to tokenize messages"),
        }
        return;
    };
    if (prompt_ids.len >= info.max_ctx) {
        req_prog.setSink(null);
        if (bw_storage) |*ebw| {
            transport.writeSseErrorAndEnd(ebw, error.ContextExceeded) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        }
        try transport.respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    const gen_opts: common.GenerateOptions = .{
        .max_tokens = payload.max_completion_tokens orelse payload.max_tokens orelse 16384,
        .sampling = resolveChatSampling(
            io,
            info,
            config,
            effort,
            .{
                .temperature = payload.temperature,
                .top_p = payload.top_p,
                .top_k = payload.top_k,
                .min_p = payload.min_p,
            },
            payload.seed,
        ),
        .reasoning_effort = effort,
        .thinking_budget_tokens = openai.resolveThinkingBudget(payload, effort),
        .include_entropy = payload.include_entropy orelse false,
        .include_hidden_state = payload.include_hidden_state orelse false,
        .latent_steps = payload.latent_steps orelse 0,
        .latent_top_k = payload.latent_top_k orelse 16,
        .latent_temp = payload.latent_temp orelse 1.0,
        .latent_min_entropy = payload.latent_min_entropy orelse 0.0,
        .latent_stop_prob = payload.latent_stop_prob orelse 0.5,
        .loop_detection = payload.loop_detection orelse true,
        .stop_sequences = stop_seqs,
        .cache_policy = cache_policy,
        .cache_namespace_hash = cache_ns_hash,
        .no_disk_cache = no_disk_cache,
        .kv_key_id = payload.kv_key_id,
        .kv_key_strict = kv_key_strict,
        .tool_mode = tool_ctrl.mode,
        .allowed_tools = tool_ctrl.allowed_tools,
        .cancel_flag = if (cancel_reg != null or stream_fd >= 0) &local_cancel_flag else null,
        .json_schema = compiled_schema,
    };
    const gen_req: llm_backend.GenerateRequest = .{
        .kind = .chat,
        .prompt_ids = prompt_ids,
        .opts = gen_opts,
        .session_id = payload.session_id,
        .raw_images = raw_images.items,
        .live_metrics = mstore,
        .progress = &req_prog,
    };

    const use_xml_tool_parser = has_tools and !caps.native_tool_calls;
    var call_id_gen = try initRequestToolCallIdGen(gpa, req_id, payload.messages);
    defer call_id_gen.deinit(gpa);

    if (is_stream) {
        if (bw_storage == null) {
            bw_storage = try req.respondStreaming(&stream_buf, .{
                .respond_options = .{
                    .status = .ok,
                    .extra_headers = if (kv_key_missing) &transport.sse_headers_kv_missing else &transport.sse_headers,
                },
            });
        }
        const bw = &bw_storage.?;
        if (include_progress) {
            prog_sink.bw = bw;
            req_prog.setSink(prog_sink.asSink());
        }
        // Stack-backed fallback allocator keeps per-token SSE chunk formatting 0-alloc (#77).
        var sse_sfa = transport.StackFallback(2048).init(gpa);
        const sse_alloc = sse_sfa.allocator();
        var sse_ctx: SseChatContext = .{
            .gpa = sse_alloc,
            .id_gpa = gpa,
            .io = io,
            .bw = bw,
            .write_mu = if (include_progress) &prog_sink.write_mu else null,
            .model = info.model_name,
            .req_id = req_id,
            .created = created,
            .scratch = .empty,
            .use_xml_tool_parser = use_xml_tool_parser,
            .call_id_gen = &call_id_gen,
            .tool_parser = tool_call.StreamParser.initWithToolsAndIdGen(gpa, use_xml_tool_parser, payload.tools, &call_id_gen),
        };
        defer sse_ctx.scratch.deinit(sse_alloc);
        defer sse_ctx.tool_parser.deinit();

        sse_ctx.writeRoleHeader() catch return;

        const stats = backend.generate(gen_req, sse_ctx.asStreamSink()) catch |err| {
            req_prog.setSink(null);
            if (local_cancel_flag.load(.acquire)) {
                req.head.keep_alive = false;
                return;
            }
            log.err("chat stream #{d} failed: {t}", .{ req_id, err });
            if (err == error.VramLimitExceeded) {
                transport.writeSseVramTooSmallAndEnd(bw, backend.lastVramShortage()) catch {
                    req.head.keep_alive = false;
                    return error.WriteFailed;
                };
                return;
            }
            transport.writeSseErrorAndEnd(bw, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        };
        defer if (stats.hidden_state) |h| gpa.free(h);
        req_prog.setSink(null);

        const finish_str = sse_ctx.writeFinal(stats) catch |err| {
            req.head.keep_alive = false;
            if (local_cancel_flag.load(.acquire)) {
                logStats("chat", true, req_id, stats);
                recordRequestMetrics(mstore, backend, stats, true, sse_ctx.totalToolCalls(), stats.finish_reason.asStr());
                return;
            }
            return if (err == error.OutOfMemory) error.OutOfMemory else error.WriteFailed;
        };
        bw.end() catch {
            req.head.keep_alive = false;
            if (local_cancel_flag.load(.acquire)) {
                logStats("chat", true, req_id, stats);
                recordRequestMetrics(mstore, backend, stats, true, sse_ctx.totalToolCalls(), finish_str);
                return;
            }
            return error.WriteFailed;
        };
        if (local_cancel_flag.load(.acquire)) req.head.keep_alive = false;
        logStats("chat", true, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, true, sse_ctx.totalToolCalls(), finish_str);
    } else {
        var acc: CollectContext = .{ .gpa = gpa, .call_id_gen = &call_id_gen };
        defer acc.deinit();

        const stats = backend.generate(gen_req, acc.asStreamSink()) catch |err| {
            if (err == error.VramLimitExceeded) {
                try transport.respondVramTooSmall(req, backend.lastVramShortage());
                return;
            }
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                error.EmptyPrompt => "empty prompt",
                error.ImageCountMismatch => "image placeholder count in prompt does not match number of attached images",
                else => "generation failed",
            };
            try transport.respondError(req, .bad_request, msg);
            return;
        };
        defer if (stats.hidden_state) |h| gpa.free(h);

        var clean_content: std.ArrayList(u8) = .empty;
        defer clean_content.deinit(gpa);
        var parsed_calls: std.ArrayList(tool_call.ToolCall) = .empty;
        defer {
            for (parsed_calls.items) |*tc| tc.deinit(gpa);
            parsed_calls.deinit(gpa);
        }

        const content_to_emit: []const u8 = if (use_xml_tool_parser) blk: {
            var sp = tool_call.StreamParser.initWithToolsAndIdGen(gpa, true, payload.tools, &call_id_gen);
            defer sp.deinit();
            const CollectSink = struct {
                gpa: Allocator,
                text: *std.ArrayList(u8),
                calls: *std.ArrayList(tool_call.ToolCall),

                fn onText(self: *@This(), s: []const u8) anyerror!void {
                    try self.text.appendSlice(self.gpa, s);
                }

                fn onCall(self: *@This(), _: u32, call: *const tool_call.ToolCall) anyerror!void {
                    const id_dup = try self.gpa.dupe(u8, call.id);
                    errdefer self.gpa.free(id_dup);
                    const name_dup = try self.gpa.dupe(u8, call.name);
                    errdefer self.gpa.free(name_dup);
                    const args_dup = try self.gpa.dupe(u8, call.arguments);
                    errdefer self.gpa.free(args_dup);
                    try self.calls.append(self.gpa, .{
                        .id = id_dup,
                        .name = name_dup,
                        .arguments = args_dup,
                    });
                }
            };
            var sink: CollectSink = .{ .gpa = gpa, .text = &clean_content, .calls = &parsed_calls };
            sp.feed(acc.content.items, &sink, CollectSink.onText, CollectSink.onCall) catch return error.OutOfMemory;
            sp.finish(&sink, CollectSink.onText, CollectSink.onCall) catch return error.OutOfMemory;
            break :blk clean_content.items;
        } else acc.content.items;

        const calls_to_emit: []const tool_call.ToolCall = if (use_xml_tool_parser) parsed_calls.items else acc.native_calls.items;

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try openai.formatChatResponseForModel(gpa, &out, info.model_name, req_id, created, content_to_emit, acc.reasoning.items, calls_to_emit, stats);
        const finish_str = if (stats.finish_reason == .length)
            "length"
        else if (calls_to_emit.len > 0)
            "tool_calls"
        else
            stats.finish_reason.asStr();
        req.respond(out.items, .{
            .status = .ok,
            .extra_headers = if (kv_key_missing) &transport.json_headers_kv_missing else &transport.json_headers,
        }) catch |err| {
            req.head.keep_alive = false;
            if (local_cancel_flag.load(.acquire)) {
                logStats("chat", false, req_id, stats);
                recordRequestMetrics(mstore, backend, stats, false, @intCast(calls_to_emit.len), finish_str);
                return;
            }
            return err;
        };
        if (local_cancel_flag.load(.acquire)) req.head.keep_alive = false;
        logStats("chat", false, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, false, @intCast(calls_to_emit.len), finish_str);
    }
}

/// Handles `POST /v1/completions` (streaming SSE and non-streaming JSON) for any
/// `LlmBackend` (`#126`).
pub fn handleCompletions(
    gpa: Allocator,
    io: std.Io,
    backend: LlmBackend,
    mstore: *metrics.MetricsStore,
    config: Config,
    req: *std.http.Server.Request,
    req_id: u64,
    stream_fd: std.posix.fd_t,
    cancel_reg: ?*cancel_registry.CancelRegistry,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    var hdr_policy_buf: [32]u8 = undefined;
    const hdr_policy = transport.copyRequestHeader(req, "x-neutrino-cache-policy", &hdr_policy_buf);
    var hdr_ns_buf: [128]u8 = undefined;
    const hdr_ns = transport.copyRequestHeader(req, "x-neutrino-namespace", &hdr_ns_buf) orelse
        transport.copyRequestHeader(req, "x-session-key", &hdr_ns_buf);
    var hdr_req_id_buf: [cancel_registry.max_id_len]u8 = undefined;
    const hdr_client_req_id = transport.copyRequestHeader(req, "x-request-id", &hdr_req_id_buf);

    var req_arena = std.heap.ArenaAllocator.init(gpa);
    defer req_arena.deinit();
    const ra = req_arena.allocator();

    const body = (try transport.readBodyOr413(ra, req, false)) orelse return;

    const parsed = std.json.parseFromSlice(openai.CompletionRequest, ra, body, .{
        .ignore_unknown_fields = true,
    }) catch {
        try transport.respondError(req, .bad_request, "invalid JSON payload");
        return;
    };
    const payload = parsed.value;
    const is_stream = payload.stream orelse false;
    const include_progress = is_stream and openai.wantsStreamProgress(payload.stream_options);

    const model_target = backend.checkModelTarget(payload.model) catch |err| {
        try respondModelAcquireError(req, backend, err);
        return;
    };

    var stop_buf: [openai.max_stop_sequences][]const u8 = undefined;
    const stop_seqs = openai.extractStopSequences(payload.stop, &stop_buf);

    const raw_policy = payload.cache_policy orelse hdr_policy;
    const cache_policy: page_cache.CachePolicy = if (raw_policy) |rp|
        page_cache.CachePolicy.parse(rp) orelse {
            try transport.respondError(req, .bad_request, "invalid cache_policy (expected: normal, ephemeral, pin)");
            return;
        }
    else
        .normal;
    const cache_ns_hash = disk_cache.hashNamespace(payload.cache_namespace orelse payload.session_key orelse hdr_ns);
    const no_disk_cache = payload.no_disk_cache orelse false;
    const kv_key_strict = payload.kv_key_strict orelse false;
    const kv_key_status = checkRequestKvKey(config, no_disk_cache, payload.kv_key_id, kv_key_strict);
    switch (kv_key_status) {
        .invalid => {
            try transport.respondError(req, .bad_request, "invalid kv_key_id (expected 1..64 ASCII [a-zA-Z0-9._:-])");
            return;
        },
        .strict_locked => {
            try transport.respondError(req, .locked, "kv_key_locked: requested L3 kv_key_id is not loaded");
            return;
        },
        .ok, .missing => {},
    }
    const kv_key_missing = (kv_key_status == .missing);

    var local_cancel_flag = std.atomic.Value(bool).init(false);
    var fallback_id_buf: [32]u8 = undefined;
    const eff_req_id = hdr_client_req_id orelse (std.mem.print(&fallback_id_buf, "req-{d}", .{req_id}) catch "");
    const cancel_handle = if (cancel_reg) |reg| reg.register(io, eff_req_id, &local_cancel_flag) else null;
    defer if (cancel_reg) |reg| reg.unregister(io, cancel_handle);
    var disconnect_watcher = transport.PeerDisconnectWatcher.start(stream_fd, &local_cancel_flag);
    defer disconnect_watcher.stop();

    const created: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), std.time.ns_per_s));
    var req_prog = mstore.beginRequest(req_id, null);
    defer req_prog.deinit();

    var stream_buf: [4096]u8 = undefined;
    var bw_storage: ?std.http.BodyWriter = null;
    var prog_sink: SseProgressSink = .{
        .gpa = gpa,
        .io = io,
        .bw = null,
        .model = switch (model_target) {
            .ready => |m| m,
            .needs_load => |m| m,
        },
        .req_id = req_id,
        .created = created,
        .is_chat = false,
        .socket_fd = if (stream_fd >= 0) stream_fd else null,
        .cancel_flag = if (cancel_reg != null or stream_fd >= 0) &local_cancel_flag else null,
    };
    if (include_progress and model_target == .needs_load) {
        bw_storage = try req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = if (kv_key_missing) &transport.sse_headers_kv_missing else &transport.sse_headers,
            },
        });
        prog_sink.bw = &bw_storage.?;
        req_prog.setSink(prog_sink.asSink());
    }
    defer req_prog.setSink(null);

    const model_lease = backend.ensureModelLoadedWithProgress(payload.model, &req_prog) catch |err| {
        req_prog.setSink(null);
        if (bw_storage) |*ebw| {
            writeModelAcquireSseErrorAndEnd(ebw, backend, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        }
        try respondModelAcquireError(req, backend, err);
        return;
    };
    defer model_lease.release();
    const info = backend.modelInfo();
    prog_sink.model = info.model_name;

    const prompt_ids = backend.encodeText(ra, payload.prompt, true) catch |err| {
        req_prog.setSink(null);
        if (bw_storage) |*ebw| {
            transport.writeSseErrorAndEnd(ebw, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        }
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.ContextExceeded => try transport.respondError(req, .bad_request, "prompt exceeds max_ctx"),
            else => try transport.respondError(req, .bad_request, "failed to tokenize prompt"),
        }
        return;
    };
    if (prompt_ids.len == 0) {
        req_prog.setSink(null);
        if (bw_storage) |*ebw| {
            transport.writeSseErrorAndEnd(ebw, error.EmptyPrompt) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        }
        try transport.respondError(req, .bad_request, "prompt must not be empty");
        return;
    }
    if (prompt_ids.len >= info.max_ctx) {
        req_prog.setSink(null);
        if (bw_storage) |*ebw| {
            transport.writeSseErrorAndEnd(ebw, error.ContextExceeded) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        }
        try transport.respondError(req, .bad_request, "prompt exceeds max_ctx");
        return;
    }

    const gen_opts: common.GenerateOptions = .{
        .max_tokens = payload.max_tokens orelse 256,
        .sampling = resolveCompletionSampling(
            io,
            info,
            config,
            .{
                .temperature = payload.temperature,
                .top_p = payload.top_p,
                .top_k = payload.top_k,
                .min_p = payload.min_p,
            },
            payload.seed,
        ),
        .reasoning_effort = .off,
        .stop_sequences = stop_seqs,
        .cache_policy = cache_policy,
        .cache_namespace_hash = cache_ns_hash,
        .no_disk_cache = no_disk_cache,
        .kv_key_id = payload.kv_key_id,
        .kv_key_strict = kv_key_strict,
        .cancel_flag = if (cancel_reg != null or stream_fd >= 0) &local_cancel_flag else null,
    };
    const gen_req: llm_backend.GenerateRequest = .{
        .kind = .completion,
        .prompt_ids = prompt_ids,
        .opts = gen_opts,
        .session_id = payload.session_id,
        .live_metrics = mstore,
        .progress = &req_prog,
    };

    if (is_stream) {
        if (bw_storage == null) {
            bw_storage = try req.respondStreaming(&stream_buf, .{
                .respond_options = .{
                    .status = .ok,
                    .extra_headers = if (kv_key_missing) &transport.sse_headers_kv_missing else &transport.sse_headers,
                },
            });
        }
        const bw = &bw_storage.?;
        if (include_progress) {
            prog_sink.bw = bw;
            req_prog.setSink(prog_sink.asSink());
        }
        var sse_sfa = transport.StackFallback(2048).init(gpa);
        const sse_alloc = sse_sfa.allocator();
        var sse_ctx: SseCompletionContext = .{
            .gpa = sse_alloc,
            .io = io,
            .bw = bw,
            .write_mu = if (include_progress) &prog_sink.write_mu else null,
            .model = info.model_name,
            .req_id = req_id,
            .created = created,
            .scratch = .empty,
        };
        defer sse_ctx.scratch.deinit(sse_alloc);

        const stats = backend.generate(gen_req, .{
            .ctx = &sse_ctx,
            .onDeltaFn = SseCompletionContext.onDelta,
        }) catch |err| {
            req_prog.setSink(null);
            if (local_cancel_flag.load(.acquire)) {
                req.head.keep_alive = false;
                return;
            }
            log.err("completion stream #{d} failed: {t}", .{ req_id, err });
            if (err == error.VramLimitExceeded) {
                transport.writeSseVramTooSmallAndEnd(bw, backend.lastVramShortage()) catch {
                    req.head.keep_alive = false;
                    return error.WriteFailed;
                };
                return;
            }
            transport.writeSseErrorAndEnd(bw, err) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            return;
        };
        req_prog.setSink(null);

        sse_ctx.writeFinal(stats) catch |err| {
            req.head.keep_alive = false;
            if (local_cancel_flag.load(.acquire)) {
                logStats("cmpl", true, req_id, stats);
                recordRequestMetrics(mstore, backend, stats, true, 0, stats.finish_reason.asStr());
                return;
            }
            return if (err == error.OutOfMemory) error.OutOfMemory else error.WriteFailed;
        };
        bw.end() catch {
            req.head.keep_alive = false;
            if (local_cancel_flag.load(.acquire)) {
                logStats("cmpl", true, req_id, stats);
                recordRequestMetrics(mstore, backend, stats, true, 0, stats.finish_reason.asStr());
                return;
            }
            return error.WriteFailed;
        };
        if (local_cancel_flag.load(.acquire)) req.head.keep_alive = false;
        logStats("cmpl", true, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, true, 0, stats.finish_reason.asStr());
    } else {
        var acc: CollectContext = .{ .gpa = gpa };
        defer acc.deinit();

        const stats = backend.generate(gen_req, acc.asStreamSink()) catch |err| {
            if (err == error.VramLimitExceeded) {
                try transport.respondVramTooSmall(req, backend.lastVramShortage());
                return;
            }
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                else => "generation failed",
            };
            try transport.respondError(req, .bad_request, msg);
            return;
        };

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try openai.formatCompletionResponseForModel(gpa, &out, info.model_name, req_id, created, acc.content.items, stats);
        req.respond(out.items, .{
            .status = .ok,
            .extra_headers = if (kv_key_missing) &transport.json_headers_kv_missing else &transport.json_headers,
        }) catch |err| {
            req.head.keep_alive = false;
            if (local_cancel_flag.load(.acquire)) {
                logStats("cmpl", false, req_id, stats);
                recordRequestMetrics(mstore, backend, stats, false, 0, stats.finish_reason.asStr());
                return;
            }
            return err;
        };
        if (local_cancel_flag.load(.acquire)) req.head.keep_alive = false;
        logStats("cmpl", false, req_id, stats);
        recordRequestMetrics(mstore, backend, stats, false, 0, stats.finish_reason.asStr());
    }
}

fn recordRequestMetrics(
    mstore: *metrics.MetricsStore,
    backend: LlmBackend,
    stats: common.GenerateStats,
    streamed: bool,
    tool_calls_count: u32,
    finish_reason: []const u8,
) void {
    var rec: metrics.RequestRecord = .{
        .stream = streamed,
        .prompt_tokens = stats.prompt_tokens,
        .cached_tokens = stats.cached_tokens,
        .completion_tokens = stats.completion_tokens,
        .prompt_ms = stats.ttft_ms,
        .prompt_tps = stats.prompt_per_second,
        .ttft_ms = stats.ttft_ms,
        .decode_ms = stats.decode_ms,
        .decode_tps = stats.tok_per_sec,
        .mtp_accepted = stats.mtp_accepted,
        .mtp_drafted = stats.mtp_drafted,
        .tool_calls = tool_calls_count,
        .vram_used_mib = backend.telemetry().vram_used_mib,
    };
    rec.setFinishReason(finish_reason);
    mstore.record(rec);
}

fn logStats(kind: []const u8, streamed: bool, req_id: u64, stats: common.GenerateStats) void {
    const acc_pct: f64 = if (stats.mtp_drafted > 0)
        100.0 * @as(f64, @floatFromInt(stats.mtp_accepted)) / @as(f64, @floatFromInt(stats.mtp_drafted))
    else
        0.0;
    const stop_str = stats.stop_reason.resolve(stats.finish_reason == .length, false).asStr();
    log.info(
        "[#{d}] {s} stream={} prompt={d} cached={d} ({d:.1} tok/s) gen={d} ttft={d:.1}ms dec={d:.1}ms ({d:.1} tok/s) mtp_acc={d:.1}% ({d}/{d}) stop={s}",
        .{
            req_id,
            kind,
            streamed,
            stats.prompt_tokens,
            stats.cached_tokens,
            stats.prompt_per_second,
            stats.completion_tokens,
            stats.ttft_ms,
            stats.decode_ms,
            stats.tok_per_sec,
            acc_pct,
            stats.mtp_accepted,
            stats.mtp_drafted,
            stop_str,
        },
    );
}

const SseProgressSink = struct {
    gpa: Allocator,
    io: std.Io,
    bw: ?*std.http.BodyWriter = null,
    model: []const u8,
    req_id: u64,
    created: i64,
    is_chat: bool,
    socket_fd: ?std.posix.fd_t = null,
    cancel_flag: ?*std.atomic.Value(bool) = null,
    dropper: progress.ProgressDropper = .{},
    write_mu: std.Io.Mutex = .init,
    write_failed: bool = false,

    fn asSink(self: *SseProgressSink) progress.Sink {
        return .{ .ctx = self, .onProgressFn = onProgress };
    }

    fn onProgress(raw: *anyopaque, snap: progress.Snapshot) void {
        const self: *SseProgressSink = @ptrCast(@alignCast(raw));
        const bw = self.bw orelse return;
        if (self.write_failed) return;
        const now = progress.nowMs(self.io);
        if (!self.dropper.shouldEmit(snap.stage, now, self.socket_fd)) return;

        var sfa = transport.StackFallback(512).init(self.gpa);
        const a = sfa.allocator();
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        const fmt_res = if (self.is_chat)
            progress.formatChatProgressSseChunk(a, &buf, self.model, self.req_id, self.created, snap)
        else
            progress.formatCompletionProgressSseChunk(a, &buf, self.model, self.req_id, self.created, snap);
        fmt_res catch return;

        self.write_mu.lockUncancelable(self.io);
        defer self.write_mu.unlock(self.io);
        if (self.write_failed) return;
        const t0 = progress.nowMs(self.io);
        bw.writer.writeAll(buf.items) catch {
            self.write_failed = true;
            if (self.cancel_flag) |cf| cf.store(true, .release);
            return;
        };
        bw.writer.flush() catch {
            self.write_failed = true;
            if (self.cancel_flag) |cf| cf.store(true, .release);
            return;
        };
        bw.flush() catch {
            self.write_failed = true;
            if (self.cancel_flag) |cf| cf.store(true, .release);
            return;
        };
        const t1 = progress.nowMs(self.io);
        const write_ms: u64 = if (t1 > t0) @intCast(t1 - t0) else 0;
        self.dropper.recordEmit(snap.stage, now, write_ms);
    }
};

fn initRequestToolCallIdGen(
    gpa: Allocator,
    req_id: u64,
    messages: []const openai.MessageJson,
) Allocator.Error!tokenizer.ToolCallIdGen {
    var gen = tokenizer.ToolCallIdGen.init(req_id);
    errdefer gen.deinit(gpa);
    for (messages) |m| {
        if (m.tool_call_id) |tid| try gen.recordExisting(gpa, tid);
        if (m.tool_calls) |tcs| {
            for (tcs) |tc| {
                if (tc.id) |cid| try gen.recordExisting(gpa, cid);
            }
        }
    }
    return gen;
}

const CollectContext = struct {
    gpa: Allocator,
    call_id_gen: ?*tokenizer.ToolCallIdGen = null,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    native_calls: std.ArrayList(tool_call.ToolCall) = .empty,

    fn deinit(self: *CollectContext) void {
        self.content.deinit(self.gpa);
        self.reasoning.deinit(self.gpa);
        for (self.native_calls.items) |*tc| tc.deinit(self.gpa);
        self.native_calls.deinit(self.gpa);
    }

    fn asStreamSink(self: *CollectContext) llm_backend.StreamSink {
        return .{
            .ctx = self,
            .onDeltaFn = onDelta,
            .onToolCallFn = onToolCall,
        };
    }

    fn onDelta(ctx: *anyopaque, kind: common.DeltaKind, text: []const u8) common.Error!void {
        const self: *CollectContext = @ptrCast(@alignCast(ctx));
        switch (kind) {
            .content => try self.content.appendSlice(self.gpa, text),
            .reasoning => try self.reasoning.appendSlice(self.gpa, text),
        }
    }

    fn onToolCall(ctx: *anyopaque, _: u32, call: *const tool_call.ToolCall) common.Error!void {
        const self: *CollectContext = @ptrCast(@alignCast(ctx));
        const model_id: ?[]const u8 = if (call.id.len > 0) call.id else null;
        const id_dup = if (self.call_id_gen) |gen|
            try gen.resolve(self.gpa, model_id)
        else
            try self.gpa.dupe(u8, call.id);
        errdefer self.gpa.free(id_dup);
        const name_dup = try self.gpa.dupe(u8, call.name);
        errdefer self.gpa.free(name_dup);
        const args_dup = try self.gpa.dupe(u8, call.arguments);
        errdefer self.gpa.free(args_dup);
        try self.native_calls.append(self.gpa, .{
            .id = id_dup,
            .name = name_dup,
            .arguments = args_dup,
        });
    }
};

/// Formats the final SSE `data: {...}\n\ndata: [DONE]\n\n` frame for
/// `/v1/chat/completions`, including optional `thinking_tokens` and logit
/// entropy signals inside `usage` (`#110`).
pub fn formatChatFinalSseChunk(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    model: []const u8,
    req_id: u64,
    created: i64,
    finish_str: []const u8,
    stats: common.GenerateStats,
) Allocator.Error!void {
    try out.print(
        gpa,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":",
        .{ req_id, created },
    );
    try openai.appendJsonString(gpa, out, model);
    const stop_reason = stats.stop_reason.resolve(stats.finish_reason == .length, std.mem.eql(u8, finish_str, "tool_calls"));
    try out.print(
        gpa,
        ",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\",\"stop_reason\":\"{s}\"}}],\"usage\":",
        .{ finish_str, stop_reason.asStr() },
    );
    try openai.appendUsageJson(gpa, out, stats);
    try out.print(
        gpa,
        ",\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"prefill_tok_s\":{d:.2},\"cached_tokens\":{d},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"decode_tok_s\":{d:.2},\"mtp_accepted\":{d},\"mtp_drafted\":{d}}}}}\n\ndata: [DONE]\n\n",
        .{
            stats.ttft_ms,
            stats.prompt_per_second,
            stats.prompt_per_second,
            stats.cached_tokens,
            stats.ttft_ms,
            stats.decode_ms,
            stats.tok_per_sec,
            stats.tok_per_sec,
            stats.mtp_accepted,
            stats.mtp_drafted,
        },
    );
}

const SseChatContext = struct {
    gpa: Allocator,
    id_gpa: Allocator,
    io: std.Io,
    bw: *std.http.BodyWriter,
    write_mu: ?*std.Io.Mutex = null,
    model: []const u8,
    req_id: u64,
    created: i64,
    scratch: std.ArrayList(u8),
    use_xml_tool_parser: bool,
    call_id_gen: *tokenizer.ToolCallIdGen,
    tool_parser: tool_call.StreamParser,
    native_tool_calls: u32 = 0,

    fn asStreamSink(self: *SseChatContext) llm_backend.StreamSink {
        return .{
            .ctx = self,
            .onDeltaFn = onDelta,
            .onToolCallFn = onNativeToolCall,
        };
    }

    fn totalToolCalls(self: *const SseChatContext) u32 {
        return self.tool_parser.call_count + self.native_tool_calls;
    }

    fn writeAndFlush(self: *SseChatContext, bytes: []const u8) std.Io.Writer.Error!void {
        if (self.write_mu) |mu| mu.lockUncancelable(self.io);
        defer if (self.write_mu) |mu| mu.unlock(self.io);
        try self.bw.writer.writeAll(bytes);
        try self.bw.writer.flush();
        try self.bw.flush();
    }

    fn writeRoleHeader(self: *SseChatContext) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try openai.appendJsonString(self.gpa, &self.scratch, self.model);
        try self.scratch.appendSlice(
            self.gpa,
            ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
        );
        try self.writeAndFlush(self.scratch.items);
    }

    fn emitTextChunk(self: *SseChatContext, text: []const u8) anyerror!void {
        self.scratch.clearRetainingCapacity();
        try openai.formatChatSseChunkForModel(self.gpa, &self.scratch, self.model, self.req_id, self.created, .content, text);
        try self.writeAndFlush(self.scratch.items);
    }

    fn emitToolCallChunk(self: *SseChatContext, index: u32, call: *const tool_call.ToolCall) anyerror!void {
        self.scratch.clearRetainingCapacity();
        try openai.formatChatToolCallSseChunkForModel(self.gpa, &self.scratch, self.model, self.req_id, self.created, index, call);
        try self.writeAndFlush(self.scratch.items);
    }

    fn onNativeToolCall(ctx: *anyopaque, index: u32, call: *const tool_call.ToolCall) common.Error!void {
        const self: *SseChatContext = @ptrCast(@alignCast(ctx));
        self.native_tool_calls += 1;
        const model_id: ?[]const u8 = if (call.id.len > 0) call.id else null;
        const resolved_id = try self.call_id_gen.resolve(self.id_gpa, model_id);
        defer self.id_gpa.free(resolved_id);
        const resolved_call: tool_call.ToolCall = .{
            .id = resolved_id,
            .name = call.name,
            .arguments = call.arguments,
        };
        self.emitToolCallChunk(index, &resolved_call) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.CallbackFailed,
        };
    }

    fn onDelta(ctx: *anyopaque, kind: common.DeltaKind, text: []const u8) common.Error!void {
        const self: *SseChatContext = @ptrCast(@alignCast(ctx));
        switch (kind) {
            .reasoning => {
                self.scratch.clearRetainingCapacity();
                try openai.formatChatSseChunkForModel(self.gpa, &self.scratch, self.model, self.req_id, self.created, .reasoning, text);
                self.writeAndFlush(self.scratch.items) catch return error.CallbackFailed;
            },
            .content => {
                if (self.use_xml_tool_parser) {
                    self.tool_parser.feed(text, self, emitTextChunk, emitToolCallChunk) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.CallbackFailed,
                    };
                } else {
                    self.emitTextChunk(text) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.CallbackFailed,
                    };
                }
            },
        }
    }

    fn writeFinal(self: *SseChatContext, stats: common.GenerateStats) (Allocator.Error || std.Io.Writer.Error)![]const u8 {
        if (self.use_xml_tool_parser) {
            self.tool_parser.finish(self, emitTextChunk, emitToolCallChunk) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.WriteFailed,
            };
        }
        const finish_str = if (stats.finish_reason == .length)
            "length"
        else if (self.totalToolCalls() > 0)
            "tool_calls"
        else
            stats.finish_reason.asStr();
        self.scratch.clearRetainingCapacity();
        try formatChatFinalSseChunk(self.gpa, &self.scratch, self.model, self.req_id, self.created, finish_str, stats);
        try self.writeAndFlush(self.scratch.items);
        return finish_str;
    }
};

const SseCompletionContext = struct {
    gpa: Allocator,
    io: std.Io,
    bw: *std.http.BodyWriter,
    write_mu: ?*std.Io.Mutex = null,
    model: []const u8,
    req_id: u64,
    created: i64,
    scratch: std.ArrayList(u8),

    fn writeAndFlush(self: *SseCompletionContext, bytes: []const u8) std.Io.Writer.Error!void {
        if (self.write_mu) |mu| mu.lockUncancelable(self.io);
        defer if (self.write_mu) |mu| mu.unlock(self.io);
        try self.bw.writer.writeAll(bytes);
        try self.bw.writer.flush();
        try self.bw.flush();
    }

    fn onDelta(ctx: *anyopaque, _: common.DeltaKind, text: []const u8) common.Error!void {
        const self: *SseCompletionContext = @ptrCast(@alignCast(ctx));
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try openai.appendJsonString(self.gpa, &self.scratch, self.model);
        try self.scratch.appendSlice(self.gpa, ",\"choices\":[{\"index\":0,\"text\":");
        try openai.appendJsonString(self.gpa, &self.scratch, text);
        try self.scratch.appendSlice(self.gpa, ",\"finish_reason\":null}]}\n\n");
        self.writeAndFlush(self.scratch.items) catch return error.CallbackFailed;
    }

    fn writeFinal(self: *SseCompletionContext, stats: common.GenerateStats) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.gpa,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try openai.appendJsonString(self.gpa, &self.scratch, self.model);
        try self.scratch.print(
            self.gpa,
            ",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.2},\"prompt_per_second\":{d:.2},\"prefill_tok_s\":{d:.2},\"cached_tokens\":{d},\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"predicted_per_second\":{d:.2},\"decode_tok_s\":{d:.2}}}}}\n\ndata: [DONE]\n\n",
            .{
                stats.finish_reason.asStr(),
                stats.prompt_tokens,
                stats.completion_tokens,
                stats.prompt_tokens + stats.completion_tokens,
                stats.ttft_ms,
                stats.prompt_per_second,
                stats.prompt_per_second,
                stats.cached_tokens,
                stats.ttft_ms,
                stats.decode_ms,
                stats.tok_per_sec,
                stats.tok_per_sec,
            },
        );
        try self.writeAndFlush(self.scratch.items);
    }
};

test "formatChatFinalSseChunk emits OpenAI usage with optional thinking_tokens and entropy (#110)" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    // 1. With thinking_tokens and entropy populated.
    try formatChatFinalSseChunk(gpa, &out, "qwen4-35b-a3b", 42, 1700000100, "stop", .{
        .prompt_tokens = 200,
        .completion_tokens = 80,
        .thinking_tokens = 64,
        .first_step_entropy = 1.2345,
        .mean_entropy = 0.75,
        .finish_reason = .stop,
    });
    const done_marker = "\n\ndata: [DONE]\n\n";
    try std.testing.expect(std.mem.startsWith(u8, out.items, "data: {"));
    try std.testing.expect(std.mem.endsWith(u8, out.items, done_marker));
    const json1 = out.items["data: ".len .. out.items.len - done_marker.len];
    var p1 = try std.json.parseFromSlice(std.json.Value, gpa, json1, .{});
    defer p1.deinit();
    const usage1 = p1.value.object.get("usage").?.object;
    try std.testing.expectEqual(@as(i64, 200), usage1.get("prompt_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 80), usage1.get("completion_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 280), usage1.get("total_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 64), usage1.get("thinking_tokens").?.integer);
    try std.testing.expect(@abs(usage1.get("first_step_entropy").?.float - 1.2345) < 1e-4);
    try std.testing.expect(@abs(usage1.get("mean_entropy").?.float - 0.75) < 1e-4);

    // 2. Without thinking or entropy: optional fields are cleanly omitted.
    out.clearRetainingCapacity();
    try formatChatFinalSseChunk(gpa, &out, "qwen4-35b-a3b", 43, 1700000101, "stop", .{
        .prompt_tokens = 50,
        .completion_tokens = 10,
        .finish_reason = .stop,
    });
    const json2 = out.items["data: ".len .. out.items.len - done_marker.len];
    var p2 = try std.json.parseFromSlice(std.json.Value, gpa, json2, .{});
    defer p2.deinit();
    const usage2 = p2.value.object.get("usage").?.object;
    try std.testing.expect(usage2.get("thinking_tokens") == null);
    try std.testing.expect(usage2.get("first_step_entropy") == null);
    try std.testing.expect(usage2.get("mean_entropy") == null);
}

test "checkRequestKvKey enforces private no_disk_cache, missing-key header, strict 423, and key_id validation (#160)" {
    const io = std.testing.io;
    var ring = l3_cache.KeyRing.init(io, false);
    defer ring.deinit();
    const cfg: Config = .{ .kv_key_ring = &ring };

    try std.testing.expectEqual(KvKeyCheck.invalid, checkRequestKvKey(cfg, false, "bad key!", false));
    try std.testing.expectEqual(KvKeyCheck.ok, checkRequestKvKey(cfg, true, "vault:0123456789abcdef", true));
    try std.testing.expectEqual(KvKeyCheck.missing, checkRequestKvKey(cfg, false, "vault:0123456789abcdef", false));
    try std.testing.expectEqual(KvKeyCheck.strict_locked, checkRequestKvKey(cfg, false, "vault:0123456789abcdef", true));

    const key: [l3_cache.crypto.key_bytes]u8 = @splat(0x23);
    _ = try ring.setKey("vault:0123456789abcdef", &key);
    try std.testing.expectEqual(KvKeyCheck.ok, checkRequestKvKey(cfg, false, "vault:0123456789abcdef", true));
}

test "initRequestToolCallIdGen deduplicates model IDs against earlier turns and same-turn calls (#195)" {
    const gpa = std.testing.allocator;
    const prev_tcs = [_]openai.ToolCallJson{.{
        .id = "call_1",
        .function = .{ .name = "ls" },
    }};
    const msgs = [_]openai.MessageJson{
        .{ .role = "user", .content = .{ .string = "check" } },
        .{ .role = "assistant", .tool_calls = &prev_tcs },
        .{ .role = "tool", .tool_call_id = "2BvuO1NRS", .content = .{ .string = "ok" } },
    };

    var gen = try initRequestToolCallIdGen(gpa, 7, &msgs);
    defer gen.deinit(gpa);

    var acc: CollectContext = .{ .gpa = gpa, .call_id_gen = &gen };
    defer acc.deinit();
    const sink = acc.asStreamSink();

    // Colliding with prior assistant tool_calls[*].id -> replaced with fresh 9-char ID.
    const c1: tool_call.ToolCall = .{ .id = @constCast("call_1"), .name = @constCast("f1"), .arguments = @constCast("{}") };
    try sink.emitToolCall(0, &c1);
    // Colliding with prior tool.tool_call_id -> replaced with fresh 9-char ID.
    const c2: tool_call.ToolCall = .{ .id = @constCast("2BvuO1NRS"), .name = @constCast("f2"), .arguments = @constCast("{}") };
    try sink.emitToolCall(1, &c2);
    // Unique model-emitted ID -> kept verbatim.
    const c3: tool_call.ToolCall = .{ .id = @constCast("ModelId99"), .name = @constCast("f3"), .arguments = @constCast("{}") };
    try sink.emitToolCall(2, &c3);
    // Duplicate of same-turn model ID -> replaced with fresh 9-char ID.
    const c4: tool_call.ToolCall = .{ .id = @constCast("ModelId99"), .name = @constCast("f4"), .arguments = @constCast("{}") };
    try sink.emitToolCall(3, &c4);

    try std.testing.expectEqual(@as(usize, 4), acc.native_calls.items.len);
    try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(acc.native_calls.items[0].id));
    try std.testing.expect(!std.mem.eql(u8, "call_1", acc.native_calls.items[0].id));
    try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(acc.native_calls.items[1].id));
    try std.testing.expect(!std.mem.eql(u8, "2BvuO1NRS", acc.native_calls.items[1].id));
    try std.testing.expectEqualStrings("ModelId99", acc.native_calls.items[2].id);
    try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(acc.native_calls.items[3].id));
    try std.testing.expect(!std.mem.eql(u8, "ModelId99", acc.native_calls.items[3].id));
    try std.testing.expect(!std.mem.eql(u8, acc.native_calls.items[0].id, acc.native_calls.items[1].id));
    try std.testing.expect(!std.mem.eql(u8, acc.native_calls.items[0].id, acc.native_calls.items[3].id));
    try std.testing.expect(!std.mem.eql(u8, acc.native_calls.items[1].id, acc.native_calls.items[3].id));
}
