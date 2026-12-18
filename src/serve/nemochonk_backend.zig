//! OpenAI HTTP/SSE & `VramArbiter` serving backend for `NemoChonk-Nano-95B-A7B`
//! (`src/nemochonk/serve_adapter.zig` + Tekken v15 chat/reasoning/tool calling, `#121` Scope #4).

const std = @import("std");
const log = std.log.scoped(.nemochonk_http);
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");
const common = @import("common.zig");
const sampler_mod = @import("sampler.zig");
const tool_call = @import("tool_call.zig");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const hub_mod = @import("hub.zig");
const transport = @import("http_transport.zig");
const chat_http = @import("chat_http.zig");
const control_http = @import("control_http.zig");
const vram_arbiter = @import("vram_arbiter.zig");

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
    model_name: []u8,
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

        const name_owned = try gpa.dupe(u8, opts.model_name orelse default_model_id);
        errdefer gpa.free(name_owned);

        const self = try gpa.create(NemoChonkBackend);
        errdefer gpa.destroy(self);

        var arbiter = vram_arbiter.VramArbiter.init(io, opts.vram_ceiling_mib);
        arbiter.configureAutoVram(opts.auto_vram, opts.vram_ceiling_mib, opts.vram_max_mib, 512, 2_000);

        self.* = .{
            .gpa = gpa,
            .io = io,
            .context = ctx,
            .tok = tok,
            .adapter = adapter,
            .arbiter = arbiter,
            .model_name = name_owned,
            .vram_ceiling_mib = opts.vram_ceiling_mib,
            .auto_vram = opts.auto_vram,
        };
        self.refreshCachedStatsLocked();
        self.attachArbiterHooks();

        const t1 = std.Io.Clock.awake.now(io).nanoseconds;
        const vb = self.cached_breakdown;
        log.info(
            "NemoChonk ready in {d:.2}s | model={s} ctx={d} mtp={d} | VRAM={d}/{d} MiB (dense={d} kv_dsa={d} hot_slabs={d} cold_mmap={d} MiB)",
            .{
                @as(f64, @floatFromInt(t1 - t0)) / 1e9,
                self.model_name,
                opts.max_ctx,
                self.adapter.mtp_depth,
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
        self.adapter.deinit();
        self.tok.deinit();
        self.gpa.free(self.model_name);
        self.context.destroy() catch |err| log.warn("nemochonk ctx destroy failed: {t}", .{err});
        self.gpa.destroy(self);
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
            .slab_bytes = nemochonk.engine.slab_total_bytes,
            .max_moe_mib = self.adapter.maxHotSlabsMib(),
            .hitRateFn = hitRateHook,
        });
    }

    fn queryCardMemHook(ctx: *anyopaque) ?vram_arbiter.CardMemSample {
        const self: *NemoChonkBackend = @ptrCast(@alignCast(ctx));
        self.context.setCurrent() catch return null;
        const mem = cuda.memInfo() catch return null;
        return .{
            .used_mib = (mem.total - mem.free) >> 20,
            .total_mib = mem.total >> 20,
        };
    }

    fn currentMoeMibHook(ctx: *anyopaque) u64 {
        const self: *NemoChonkBackend = @ptrCast(@alignCast(ctx));
        self.stats_mu.lockUncancelable(self.io);
        defer self.stats_mu.unlock(self.io);
        return self.cached_breakdown.hot_slabs_mib;
    }

    fn setMoeMibHook(ctx: *anyopaque, target_mib: u64, _: bool) void {
        const self: *NemoChonkBackend = @ptrCast(@alignCast(ctx));
        self.engine_mu.lockUncancelable(self.io);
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
        const self: *NemoChonkBackend = @ptrCast(@alignCast(ctx));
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

    /// Vision encoder is not yet wired into NemoChonk serve mode.
    pub fn hasVision(_: *const NemoChonkBackend) bool {
        return false;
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
            .moe_policy = .lru,
            .vision_enabled = false,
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

    /// Handles `POST /v1/chat/completions` with Tekken v15 chat templating,
    /// `[THINK]`/`[/THINK]` streaming `reasoning_content`, `[TOOL_CALLS]` parsing,
    /// exact prefix KV reuse, lossless MTP-2/MTP-3, and `min_p`/`top_p`/`temperature` sampling.
    pub fn handleChatCompletions(
        self: *NemoChonkBackend,
        gpa: Allocator,
        io: std.Io,
        mstore: *metrics.MetricsStore,
        config: hub_mod.Config,
        req: *std.http.Server.Request,
        req_id: u64,
    ) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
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

        const msgs = buildTekkenMessages(ra, payload.messages) catch {
            try transport.respondError(req, .bad_request, "failed to convert chat messages");
            return;
        };

        var tools_json: ?[]u8 = null;
        if (openai.toolsEnabled(payload)) {
            tools_json = try std.json.Stringify.valueAlloc(ra, payload.tools.?, .{});
        }

        var total_input_bytes: usize = if (tools_json) |tj| tj.len else 0;
        for (msgs) |m| {
            total_input_bytes += m.content.len + m.reasoning_content.len;
            for (m.tool_calls) |tc| total_input_bytes += tc.name.len + tc.arguments.len + tc.id.len;
        }
        if (self.tok.exceedsMaxContextBytes(total_input_bytes, self.maxContext())) {
            try transport.respondError(req, .bad_request, "prompt exceeds max_ctx");
            return;
        }

        const effort = openai.resolveReasoningEffort(payload, config.default_reasoning_effort);
        const prompt_ids = self.tok.encodeChatMessages(ra, msgs, .{
            .reasoning_effort = effort,
            .tools_json = tools_json,
            .add_generation_prompt = true,
        }) catch |err| {
            const msg = switch (err) {
                error.InvalidRole => "unsupported message role for Tekken v15 chat template",
                else => "failed to tokenize messages",
            };
            try transport.respondError(req, .bad_request, msg);
            return;
        };
        if (prompt_ids.len >= self.maxContext()) {
            try transport.respondError(req, .bad_request, "prompt exceeds max_ctx");
            return;
        }

        var stop_buf: [openai.max_stop_sequences][]const u8 = undefined;
        const stop_seqs = openai.extractStopSequences(payload.stop, &stop_buf);

        // Mistral 5 recommended sampling defaults: temperature=1.0, top_p=1.0, min_p=0.005 (or greedy when temp=0).
        const sampling_params: sampler_mod.Params = .{
            .temperature = payload.temperature orelse 1.0,
            .top_p = payload.top_p orelse 1.0,
            .top_k = payload.top_k orelse 0,
            .min_p = payload.min_p orelse 0.005,
            .seed = payload.seed orelse @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(io, .real).toNanoseconds()))),
        };
        var samp_holder = SamplerAdapter{
            .sampler = sampler_mod.Sampler.init(sampling_params.seed),
            .params = sampling_params,
        };
        const gen_req: nemochonk.serve_adapter.GenerateRequest = .{
            .max_tokens = payload.max_completion_tokens orelse payload.max_tokens orelse 10240,
            .eos_id = self.tok.eos_id,
            .is_greedy = sampling_params.isGreedy(),
            .sampler = if (sampling_params.isGreedy()) null else samp_holder.asHook(),
        };

        const is_stream = payload.stream orelse false;
        const created: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), std.time.ns_per_s));

        if (is_stream) {
            var stream_buf: [4096]u8 = undefined;
            var bw = try req.respondStreaming(&stream_buf, .{
                .respond_options = .{
                    .status = .ok,
                    .extra_headers = &transport.sse_headers,
                },
            });
            var sse_sfa = transport.StackFallback(2048).init(gpa);
            const sse_alloc = sse_sfa.allocator();
            var sse_ctx = SseChatDriver{
                .gpa = gpa,
                .sse_alloc = sse_alloc,
                .tok = &self.tok,
                .bw = &bw,
                .model = self.model_name,
                .req_id = req_id,
                .created = created,
                .scratch = .empty,
                .parser = tokenizer.tekken.StreamParser.init(gpa),
                .stop_matcher = common.StopMatcher.init(stop_seqs),
            };
            defer sse_ctx.deinit();

            sse_ctx.writeRoleHeader() catch return;

            const gen_res = self.runLockedGenerate(prompt_ids, gen_req, sse_ctx.asTokenSink()) catch |err| {
                log.err("nemochonk chat stream #{d} failed: {t}", .{ req_id, err });
                transport.writeSseErrorAndEnd(&bw, mapAdapterError(err)) catch {
                    req.head.keep_alive = false;
                    return error.WriteFailed;
                };
                return;
            };

            sse_ctx.finish() catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            const stats = toCommonStats(gen_res, sse_ctx.parser.thinking_tokens);
            const finish_str = sse_ctx.writeFinal(stats) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            bw.end() catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            self.recordRequest(mstore, stats, true, sse_ctx.parser.call_count, finish_str, req_id, "chat");
        } else {
            var acc = CollectChatDriver{
                .gpa = gpa,
                .tok = &self.tok,
                .parser = tokenizer.tekken.StreamParser.init(gpa),
                .stop_matcher = common.StopMatcher.init(stop_seqs),
            };
            defer acc.deinit();

            const gen_res = self.runLockedGenerate(prompt_ids, gen_req, acc.asTokenSink()) catch |err| {
                const msg = switch (err) {
                    error.ContextExceeded => "prompt exceeds max_ctx",
                    error.EmptyPrompt => "empty prompt",
                    else => "generation failed",
                };
                try transport.respondError(req, .bad_request, msg);
                return;
            };
            acc.finish() catch return error.OutOfMemory;

            const stats = toCommonStats(gen_res, acc.parser.thinking_tokens);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpa);
            try openai.formatChatResponseForModel(
                gpa,
                &out,
                self.model_name,
                req_id,
                created,
                acc.content.items,
                acc.reasoning.items,
                acc.calls.items,
                stats,
            );
            try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.json_headers });

            const finish_str = if (stats.finish_reason == .length)
                "length"
            else if (acc.calls.items.len > 0)
                "tool_calls"
            else
                stats.finish_reason.asStr();
            self.recordRequest(mstore, stats, false, @intCast(acc.calls.items.len), finish_str, req_id, "chat");
        }
    }

    /// Handles `POST /v1/completions` (streaming SSE and non-streaming JSON).
    pub fn handleCompletions(
        self: *NemoChonkBackend,
        gpa: Allocator,
        io: std.Io,
        mstore: *metrics.MetricsStore,
        req: *std.http.Server.Request,
        req_id: u64,
    ) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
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
        if (self.tok.exceedsMaxContextBytes(payload.prompt.len, self.maxContext())) {
            try transport.respondError(req, .bad_request, "prompt exceeds max_ctx");
            return;
        }
        const prompt_ids = try self.tok.encode(ra, payload.prompt, true);
        if (prompt_ids.len == 0) {
            try transport.respondError(req, .bad_request, "prompt must not be empty");
            return;
        }
        if (prompt_ids.len >= self.maxContext()) {
            try transport.respondError(req, .bad_request, "prompt exceeds max_ctx");
            return;
        }

        var stop_buf: [openai.max_stop_sequences][]const u8 = undefined;
        const stop_seqs = openai.extractStopSequences(payload.stop, &stop_buf);
        const sampling_params: sampler_mod.Params = .{
            .temperature = payload.temperature orelse 0.0,
            .top_p = payload.top_p orelse 1.0,
            .top_k = payload.top_k orelse 0,
            .min_p = payload.min_p orelse 0.005,
            .seed = payload.seed orelse @truncate(@as(u96, @bitCast(std.Io.Timestamp.now(io, .real).toNanoseconds()))),
        };
        var samp_holder = SamplerAdapter{
            .sampler = sampler_mod.Sampler.init(sampling_params.seed),
            .params = sampling_params,
        };
        const gen_req: nemochonk.serve_adapter.GenerateRequest = .{
            .max_tokens = payload.max_tokens orelse 256,
            .eos_id = self.tok.eos_id,
            .is_greedy = sampling_params.isGreedy(),
            .sampler = if (sampling_params.isGreedy()) null else samp_holder.asHook(),
        };

        const is_stream = payload.stream orelse false;
        const created: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).toNanoseconds(), std.time.ns_per_s));

        if (is_stream) {
            var stream_buf: [4096]u8 = undefined;
            var bw = try req.respondStreaming(&stream_buf, .{
                .respond_options = .{ .status = .ok, .extra_headers = &transport.sse_headers },
            });
            var sse_sfa = transport.StackFallback(2048).init(gpa);
            const sse_alloc = sse_sfa.allocator();
            var driver = SseCompletionDriver{
                .gpa = gpa,
                .sse_alloc = sse_alloc,
                .tok = &self.tok,
                .bw = &bw,
                .model = self.model_name,
                .req_id = req_id,
                .created = created,
                .stop_matcher = common.StopMatcher.init(stop_seqs),
            };
            defer driver.deinit();

            const gen_res = self.runLockedGenerate(prompt_ids, gen_req, driver.asTokenSink()) catch |err| {
                transport.writeSseErrorAndEnd(&bw, mapAdapterError(err)) catch {
                    req.head.keep_alive = false;
                    return error.WriteFailed;
                };
                return;
            };
            driver.finish() catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            const stats = toCommonStats(gen_res, 0);
            driver.writeFinal(stats) catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            bw.end() catch {
                req.head.keep_alive = false;
                return error.WriteFailed;
            };
            self.recordRequest(mstore, stats, true, 0, stats.finish_reason.asStr(), req_id, "cmpl");
        } else {
            var acc = CollectChatDriver{
                .gpa = gpa,
                .tok = &self.tok,
                .parser = tokenizer.tekken.StreamParser.init(gpa),
                .stop_matcher = common.StopMatcher.init(stop_seqs),
            };
            defer acc.deinit();

            const gen_res = self.runLockedGenerate(prompt_ids, gen_req, acc.asTokenSink()) catch |err| {
                const msg = switch (err) {
                    error.ContextExceeded => "prompt exceeds max_ctx",
                    else => "generation failed",
                };
                try transport.respondError(req, .bad_request, msg);
                return;
            };
            acc.finish() catch return error.OutOfMemory;
            const stats = toCommonStats(gen_res, 0);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpa);
            try openai.formatCompletionResponseForModel(gpa, &out, self.model_name, req_id, created, acc.content.items, stats);
            try req.respond(out.items, .{ .status = .ok, .extra_headers = &transport.json_headers });
            self.recordRequest(mstore, stats, false, 0, stats.finish_reason.asStr(), req_id, "cmpl");
        }
    }

    /// Handles `GET /v1/vram/status` returning the unified `VramArbiter` status JSON.
    pub fn handleVramStatus(
        self: *NemoChonkBackend,
        gpa: Allocator,
        req: *std.http.Server.Request,
        method: std.http.Method,
    ) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
        if (method != .GET) {
            try transport.respondControlError(req, .method_not_allowed, "use GET");
            return;
        }
        const st = self.arbiter.statusSnapshot();
        const body = try control_http.renderVramStatusJson(gpa, st);
        defer gpa.free(body);
        try req.respond(body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
    }

    /// Handles `GET`/`POST /v1/vram/budget` to inspect or dynamically resize NemoChonk's hot MXFP4 slab pool.
    pub fn handleVramBudget(
        self: *NemoChonkBackend,
        gpa: Allocator,
        req: *std.http.Server.Request,
        method: std.http.Method,
    ) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
        if (method == .GET) {
            const t = self.telemetry();
            const vb = t.vram_breakdown orelse metrics.VramBreakdown{};
            var buf: [512]u8 = undefined;
            const body = std.mem.print(
                &buf,
                "{{\"enabled\":true,\"vram_moe_mib\":{d},\"host_mirror_mib\":{d},\"dense_mib\":{d},\"kv_dsa_mib\":{d}," ++
                    "\"hit_rate\":{d:.4},\"policy\":\"lru\",\"vram_ceiling_mib\":{d},\"vram_used_mib\":{d}}}\n",
                .{
                    vb.hot_slabs_mib,
                    vb.cold_mmap_mib,
                    vb.dense_mib,
                    vb.kv_dsa_mib,
                    vb.hot_hit_pct / 100.0,
                    t.vram_ceiling_mib,
                    t.vram_used_mib,
                },
            ) catch "{\"enabled\":true}\n";
            try req.respond(body, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            return;
        }
        if (method == .POST) {
            const body = (try transport.readBodyOr413(gpa, req, true)) orelse return;
            defer gpa.free(body);
            const parsed = std.json.parseFromSlice(openai.VramBudgetRequest, gpa, body, .{ .ignore_unknown_fields = true }) catch {
                try transport.respondControlError(req, .bad_request, "invalid JSON payload");
                return;
            };
            defer parsed.deinit();
            const p = parsed.value;
            if (p.vram_ceiling_mib) |c| {
                self.vram_ceiling_mib = @min(c, self.arbiter.hard_ceiling_mib);
            }
            if (p.auto_vram) |av| {
                self.auto_vram = av;
            }
            if (p.vram_ceiling_mib != null or p.auto_vram != null) {
                self.arbiter.setBounds(p.vram_ceiling_mib, null, null, null, p.auto_vram);
            }
            if (p.moe_vram_mib) |m| {
                setMoeMibHook(self, m, true);
            }
            const t = self.telemetry();
            const vb = t.vram_breakdown orelse metrics.VramBreakdown{};
            var buf: [512]u8 = undefined;
            const resp = std.mem.print(
                &buf,
                "{{\"actual_moe_mib\":{d},\"vram_ceiling_mib\":{d},\"vram_used_mib\":{d},\"auto_vram\":{}}}\n",
                .{ vb.hot_slabs_mib, t.vram_ceiling_mib, t.vram_used_mib, t.auto_vram },
            ) catch "{}\n";
            try req.respond(resp, .{ .status = .ok, .extra_headers = &transport.control_json_headers });
            return;
        }
        try transport.respondControlError(req, .method_not_allowed, "use GET or POST");
    }

    fn runLockedGenerate(
        self: *NemoChonkBackend,
        prompt_ids: []const u32,
        gen_req: nemochonk.serve_adapter.GenerateRequest,
        sink: nemochonk.serve_adapter.TokenSink,
    ) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.GenerateResult {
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
        const res = try self.adapter.generate(prompt_ids, gen_req, sink);

        self.stats_mu.lockUncancelable(self.io);
        if (res.tok_per_sec > 0) self.last_decode_tps = res.tok_per_sec;
        if (res.prompt_per_second > 0) self.last_prefill_tps = res.prompt_per_second;
        self.stats_mu.unlock(self.io);

        return res;
    }

    fn recordRequest(
        self: *NemoChonkBackend,
        mstore: *metrics.MetricsStore,
        stats: common.GenerateStats,
        streamed: bool,
        tool_calls_count: u32,
        finish_reason: []const u8,
        req_id: u64,
        kind: []const u8,
    ) void {
        const acc_pct: f64 = if (stats.mtp_drafted > 0)
            100.0 * @as(f64, @floatFromInt(stats.mtp_accepted)) / @as(f64, @floatFromInt(stats.mtp_drafted))
        else
            0.0;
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
                finish_reason,
            },
        );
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
            .vram_used_mib = self.telemetry().vram_used_mib,
        };
        rec.setFinishReason(finish_reason);
        mstore.record(rec);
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

/// Converts OpenAI JSON messages into Tekken v15 `ChatMessage`s inside an arena.
pub fn buildTekkenMessages(
    ra: Allocator,
    raw_msgs: []const openai.MessageJson,
) Allocator.Error![]tokenizer.tekken.ChatMessage {
    const out = try ra.alloc(tokenizer.tekken.ChatMessage, raw_msgs.len);
    for (raw_msgs, out) |src, *dst| {
        const content_slice: []const u8 = (try openai.extractMessageText(ra, src.content)) orelse "";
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

const SseChatDriver = struct {
    gpa: Allocator,
    sse_alloc: Allocator,
    tok: *const TekkenTokenizer,
    bw: *std.http.BodyWriter,
    model: []const u8,
    req_id: u64,
    created: i64,
    scratch: std.ArrayList(u8),
    parser: tokenizer.tekken.StreamParser,
    stop_matcher: common.StopMatcher,

    fn deinit(self: *SseChatDriver) void {
        self.stop_matcher.deinit(self.gpa);
        self.parser.deinit();
        self.scratch.deinit(self.sse_alloc);
    }

    fn asTokenSink(self: *SseChatDriver) nemochonk.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }

    fn writeRoleHeader(self: *SseChatDriver) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.sse_alloc,
            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try openai.appendJsonString(self.sse_alloc, &self.scratch, self.model);
        try self.scratch.appendSlice(
            self.sse_alloc,
            ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
        );
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.writer.flush();
        try self.bw.flush();
    }

    fn writeDelta(self: *SseChatDriver, kind: common.DeltaKind, text: []const u8) anyerror!void {
        if (text.len == 0) return;
        self.scratch.clearRetainingCapacity();
        try openai.formatChatSseChunkForModel(self.sse_alloc, &self.scratch, self.model, self.req_id, self.created, kind, text);
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.writer.flush();
        try self.bw.flush();
    }

    fn onStopSinkEmit(ctx: *anyopaque, kind: common.DeltaKind, text: []const u8) common.Error!void {
        const self: *SseChatDriver = @ptrCast(@alignCast(ctx));
        self.writeDelta(kind, text) catch return error.CallbackFailed;
    }

    fn onReasoning(self: *SseChatDriver, text: []const u8) anyerror!void {
        try self.writeDelta(.reasoning, text);
    }

    fn onContent(self: *SseChatDriver, text: []const u8) anyerror!void {
        _ = try self.stop_matcher.push(self.gpa, .content, text, .{
            .ctx = self,
            .emitFn = onStopSinkEmit,
        });
    }

    fn onToolCall(self: *SseChatDriver, idx: u32, call: *const tokenizer.tekken.ParsedToolCall) anyerror!void {
        const tc = tool_call.ToolCall{
            .id = call.id,
            .name = call.name,
            .arguments = call.arguments,
        };
        self.scratch.clearRetainingCapacity();
        try openai.formatChatToolCallSseChunkForModel(self.sse_alloc, &self.scratch, self.model, self.req_id, self.created, idx, &tc);
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.writer.flush();
        try self.bw.flush();
    }

    fn onToken(ctx: *anyopaque, tid: u32) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.TokenAction {
        const self: *SseChatDriver = @ptrCast(@alignCast(ctx));
        self.parser.feedToken(self.tok, tid, self, onReasoning, onContent, onToolCall) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.CallbackFailed,
        };
        return if (self.stop_matcher.matched) .stop else .cont;
    }

    fn finish(self: *SseChatDriver) anyerror!void {
        try self.parser.finish(self, onReasoning, onContent, onToolCall);
        try self.stop_matcher.flush(.{ .ctx = self, .emitFn = onStopSinkEmit });
    }

    fn writeFinal(self: *SseChatDriver, stats: common.GenerateStats) (Allocator.Error || std.Io.Writer.Error)![]const u8 {
        const finish_str = if (stats.finish_reason == .length)
            "length"
        else if (self.parser.call_count > 0)
            "tool_calls"
        else
            stats.finish_reason.asStr();
        self.scratch.clearRetainingCapacity();
        try chat_http.formatChatFinalSseChunk(self.sse_alloc, &self.scratch, self.model, self.req_id, self.created, finish_str, stats);
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.writer.flush();
        try self.bw.flush();
        return finish_str;
    }
};

const CollectChatDriver = struct {
    gpa: Allocator,
    tok: *const TekkenTokenizer,
    parser: tokenizer.tekken.StreamParser,
    stop_matcher: common.StopMatcher,
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(tool_call.ToolCall) = .empty,

    fn deinit(self: *CollectChatDriver) void {
        self.stop_matcher.deinit(self.gpa);
        self.parser.deinit();
        self.reasoning.deinit(self.gpa);
        self.content.deinit(self.gpa);
        for (self.calls.items) |*tc| tc.deinit(self.gpa);
        self.calls.deinit(self.gpa);
    }

    fn asTokenSink(self: *CollectChatDriver) nemochonk.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }

    fn onStopSinkEmit(ctx: *anyopaque, _: common.DeltaKind, text: []const u8) common.Error!void {
        const self: *CollectChatDriver = @ptrCast(@alignCast(ctx));
        try self.content.appendSlice(self.gpa, text);
    }

    fn onReasoning(self: *CollectChatDriver, text: []const u8) anyerror!void {
        try self.reasoning.appendSlice(self.gpa, text);
    }

    fn onContent(self: *CollectChatDriver, text: []const u8) anyerror!void {
        _ = try self.stop_matcher.push(self.gpa, .content, text, .{
            .ctx = self,
            .emitFn = onStopSinkEmit,
        });
    }

    fn onToolCall(self: *CollectChatDriver, _: u32, call: *const tokenizer.tekken.ParsedToolCall) anyerror!void {
        const id_d = try self.gpa.dupe(u8, call.id);
        errdefer self.gpa.free(id_d);
        const nm_d = try self.gpa.dupe(u8, call.name);
        errdefer self.gpa.free(nm_d);
        const ar_d = try self.gpa.dupe(u8, call.arguments);
        errdefer self.gpa.free(ar_d);
        try self.calls.append(self.gpa, .{ .id = id_d, .name = nm_d, .arguments = ar_d });
    }

    fn onToken(ctx: *anyopaque, tid: u32) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.TokenAction {
        const self: *CollectChatDriver = @ptrCast(@alignCast(ctx));
        self.parser.feedToken(self.tok, tid, self, onReasoning, onContent, onToolCall) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.CallbackFailed,
        };
        return if (self.stop_matcher.matched) .stop else .cont;
    }

    fn finish(self: *CollectChatDriver) anyerror!void {
        try self.parser.finish(self, onReasoning, onContent, onToolCall);
        try self.stop_matcher.flush(.{ .ctx = self, .emitFn = onStopSinkEmit });
    }
};

const SseCompletionDriver = struct {
    gpa: Allocator,
    sse_alloc: Allocator,
    tok: *const TekkenTokenizer,
    bw: *std.http.BodyWriter,
    model: []const u8,
    req_id: u64,
    created: i64,
    scratch: std.ArrayList(u8) = .empty,
    utf8_dec: tokenizer.tekken.Utf8StreamDecoder = .{},
    utf8_buf: std.ArrayList(u8) = .empty,
    stop_matcher: common.StopMatcher,

    fn deinit(self: *SseCompletionDriver) void {
        self.stop_matcher.deinit(self.gpa);
        self.utf8_buf.deinit(self.gpa);
        self.scratch.deinit(self.sse_alloc);
    }

    fn asTokenSink(self: *SseCompletionDriver) nemochonk.serve_adapter.TokenSink {
        return .{ .ctx = self, .onTokenFn = onToken };
    }

    fn emitChunk(ctx: *anyopaque, _: common.DeltaKind, text: []const u8) common.Error!void {
        const self: *SseCompletionDriver = @ptrCast(@alignCast(ctx));
        if (text.len == 0) return;
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.sse_alloc,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try openai.appendJsonString(self.sse_alloc, &self.scratch, self.model);
        try self.scratch.appendSlice(self.sse_alloc, ",\"choices\":[{\"index\":0,\"text\":");
        try openai.appendJsonString(self.sse_alloc, &self.scratch, text);
        try self.scratch.appendSlice(self.sse_alloc, ",\"finish_reason\":null}]}\n\n");
        self.bw.writer.writeAll(self.scratch.items) catch return error.CallbackFailed;
        self.bw.writer.flush() catch return error.CallbackFailed;
        self.bw.flush() catch return error.CallbackFailed;
    }

    fn onToken(ctx: *anyopaque, tid: u32) nemochonk.serve_adapter.Error!nemochonk.serve_adapter.TokenAction {
        const self: *SseCompletionDriver = @ptrCast(@alignCast(ctx));
        if (tid >= self.tok.vocab_size or self.tok.is_special[tid]) return .cont;
        self.utf8_buf.clearRetainingCapacity();
        try self.utf8_dec.push(self.gpa, self.tok.piece(tid), &self.utf8_buf);
        if (self.utf8_buf.items.len > 0) {
            _ = self.stop_matcher.push(self.gpa, .content, self.utf8_buf.items, .{
                .ctx = self,
                .emitFn = emitChunk,
            }) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.CallbackFailed,
            };
        }
        return if (self.stop_matcher.matched) .stop else .cont;
    }

    fn finish(self: *SseCompletionDriver) anyerror!void {
        self.utf8_buf.clearRetainingCapacity();
        try self.utf8_dec.flush(self.gpa, &self.utf8_buf);
        if (self.utf8_buf.items.len > 0) {
            _ = try self.stop_matcher.push(self.gpa, .content, self.utf8_buf.items, .{
                .ctx = self,
                .emitFn = emitChunk,
            });
        }
        try self.stop_matcher.flush(.{ .ctx = self, .emitFn = emitChunk });
    }

    fn writeFinal(self: *SseCompletionDriver, stats: common.GenerateStats) (Allocator.Error || std.Io.Writer.Error)!void {
        self.scratch.clearRetainingCapacity();
        try self.scratch.print(
            self.sse_alloc,
            "data: {{\"id\":\"cmpl-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":",
            .{ self.req_id, self.created },
        );
        try openai.appendJsonString(self.sse_alloc, &self.scratch, self.model);
        try self.scratch.print(
            self.sse_alloc,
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
        try self.bw.writer.writeAll(self.scratch.items);
        try self.bw.writer.flush();
        try self.bw.flush();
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
    const msgs = try buildTekkenMessages(ra, parsed.value.messages);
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
