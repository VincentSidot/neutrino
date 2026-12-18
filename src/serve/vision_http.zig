//! Native 1-pass `VQAScore` (`POST /v1/vision/score`) HTTP handler (`#113`).
//!
//! Evaluates 1..32 atomic yes/no clauses against an image on the already-resident
//! Qwen4-35B-A3B + `mmproj` (`0 MiB` extra VRAM). `mmproj` and the shared image
//! KV prefix are encoded once and reused across clauses via `vision_cache` and
//! `RadixPageCache`; each clause runs a single forward pass (`max_tokens = 1`)
//! capturing raw `"Yes"` / `"No"` logits directly without autoregressive decoding.

const std = @import("std");
const log = std.log.scoped(.http);
const tokenizer = @import("tokenizer");
const vision = @import("vision");
const common = @import("common.zig");
const openai = @import("openai.zig");
const transport = @import("http_transport.zig");
const scheduler = @import("scheduler.zig");
const llm_backend = @import("llm_backend.zig");

const Allocator = std.mem.Allocator;

/// Maximum number of atomic clauses accepted in a single `POST /v1/vision/score` call.
pub const max_clauses: usize = 32;

/// Parsed `POST /v1/vision/score` JSON request payload (`#113`).
pub const VisionScoreRequest = struct {
    /// Base64 image data URI (`data:image/...;base64,...`) or raw base64 payload.
    image: []const u8,
    /// Atomic yes/no verification clauses (`1..32` non-empty UTF-8 strings).
    clauses: []const []const u8,
};

/// Errors returned while parsing and validating a `VisionScoreRequest`.
pub const ParseError = error{
    OutOfMemory,
    InvalidJson,
    EmptyImage,
    EmptyClauses,
    TooManyClauses,
    InvalidClause,
};

/// Per-clause calibrated `VQAScore` output (`#113`).
pub const ClauseScore = struct {
    clause: []const u8,
    p_yes: f64,
    logit_yes: f32,
    logit_no: f32,
};

/// Parses and validates a `POST /v1/vision/score` JSON body.
pub fn parseScoreRequest(gpa: Allocator, body: []const u8) ParseError!std.json.Parsed(VisionScoreRequest) {
    const parsed = std.json.parseFromSlice(VisionScoreRequest, gpa, body, .{
        .ignore_unknown_fields = true,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    errdefer parsed.deinit();

    const p = parsed.value;
    if (std.mem.trim(u8, p.image, " \t\r\n").len == 0) return error.EmptyImage;
    if (p.clauses.len == 0) return error.EmptyClauses;
    if (p.clauses.len > max_clauses) return error.TooManyClauses;
    for (p.clauses) |c| {
        const trimmed = std.mem.trim(u8, c, " \t\r\n");
        if (trimmed.len == 0 or !std.unicode.utf8ValidateSlice(trimmed)) return error.InvalidClause;
    }
    return parsed;
}

/// Computes the numerically stable 2-class softmax probability
/// `P("Yes") = exp(logit_yes - m) / (exp(logit_yes - m) + exp(logit_no - m))`
/// where `m = max(logit_yes, logit_no)` (`#113`, VQAScore arXiv:2404.01291).
pub fn calibrateYesProbability(logit_yes: f32, logit_no: f32) f64 {
    if (!std.math.isFinite(logit_yes) and !std.math.isFinite(logit_no)) return 0.5;
    if (!std.math.isFinite(logit_yes)) return if (logit_yes > 0) 1.0 else 0.0;
    if (!std.math.isFinite(logit_no)) return if (logit_no > 0) 0.0 else 1.0;
    const ly: f64 = @floatCast(logit_yes);
    const ln: f64 = @floatCast(logit_no);
    const m = @max(ly, ln);
    const ey = @exp(ly - m);
    const en = @exp(ln - m);
    const denom = ey + en;
    if (denom <= 0.0 or !std.math.isFinite(denom)) return 0.5;
    return ey / denom;
}

/// Builds the concise user prompt suffix for one atomic VQAScore clause (`#113`).
pub fn formatClausePrompt(gpa: Allocator, clause: []const u8) Allocator.Error![]u8 {
    const trimmed = std.mem.trim(u8, clause, " \t\r\n");
    if (trimmed.len > 0 and trimmed[trimmed.len - 1] == '?') {
        return gpa.print("{s} Answer with only Yes or No.", .{trimmed});
    }
    return gpa.print("Does this image show: {s}? Answer with only Yes or No.", .{trimmed});
}

fn finiteOrZero(v: f32) f64 {
    return if (std.math.isFinite(v)) @floatCast(v) else 0.0;
}

/// Formats the `POST /v1/vision/score` JSON response payload (`#113`).
pub fn formatScoreResponseJson(
    gpa: Allocator,
    model: []const u8,
    scores: []const ClauseScore,
    mean_score: f64,
    elapsed_ms: f64,
) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, "{\"model\":");
    try openai.appendJsonString(gpa, &out, model);
    try out.appendSlice(gpa, ",\"scores\":[");
    for (scores, 0..) |s, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "{\"clause\":");
        try openai.appendJsonString(gpa, &out, s.clause);
        try out.print(
            gpa,
            ",\"p_yes\":{d:.6},\"logit_yes\":{d:.4},\"logit_no\":{d:.4}}}",
            .{ s.p_yes, finiteOrZero(s.logit_yes), finiteOrZero(s.logit_no) },
        );
    }
    try out.print(
        gpa,
        "],\"mean_score\":{d:.6},\"elapsed_ms\":{d:.2}}}\n",
        .{ mean_score, elapsed_ms },
    );
    return out.toOwnedSlice(gpa);
}

fn resolveAnswerTokenId(
    ra: Allocator,
    tok: *const tokenizer.Tokenizer,
    primary: []const u8,
    fallback: []const u8,
) ?u32 {
    if (tok.encode(ra, primary, false)) |ids| {
        if (ids.len >= 1) return ids[0];
    } else |err| {
        log.debug("primary answer token encode failed for '{s}': {t}", .{ primary, err });
    }
    if (tok.encode(ra, fallback, false)) |ids| {
        if (ids.len >= 1) return ids[0];
    } else |err| {
        log.debug("fallback answer token encode failed for '{s}': {t}", .{ fallback, err });
    }
    return null;
}

/// Handles `POST /v1/vision/score` (native 1-pass `VQAScore` on resident Qwen4 + `mmproj`).
pub fn handleScore(
    gpa: Allocator,
    io: std.Io,
    backend: anytype,
    req: *std.http.Server.Request,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (!backend.hasVision()) {
        try transport.respondError(req, .not_implemented, "vision scoring requires multi-client build started with --mmproj <mmproj.gguf>");
        return;
    }

    const t0 = std.Io.Timestamp.now(io, .awake);

    var req_arena = std.heap.ArenaAllocator.init(gpa);
    defer req_arena.deinit();
    const ra = req_arena.allocator();

    const body = (try transport.readBodyOr413(ra, req, false)) orelse return;

    const parsed = parseScoreRequest(ra, body) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidJson => {
            try transport.respondError(req, .bad_request, "invalid JSON payload");
            return;
        },
        error.EmptyImage => {
            try transport.respondError(req, .bad_request, "image must not be empty");
            return;
        },
        error.EmptyClauses => {
            try transport.respondError(req, .bad_request, "clauses must not be empty");
            return;
        },
        error.TooManyClauses => {
            try transport.respondError(req, .bad_request, "clauses exceeds maximum of 32");
            return;
        },
        error.InvalidClause => {
            try transport.respondError(req, .bad_request, "clauses must be non-empty UTF-8 strings");
            return;
        },
    };
    const payload = parsed.value;

    const yes_id = resolveAnswerTokenId(ra, backend.tok(), "Yes", " Yes") orelse {
        try transport.respondError(req, .internal_server_error, "failed to resolve Yes token id");
        return;
    };
    const no_id = resolveAnswerTokenId(ra, backend.tok(), "No", " No") orelse {
        try transport.respondError(req, .internal_server_error, "failed to resolve No token id");
        return;
    };

    // Decode image once on `gpa` so ownership can transfer to `MultiClientHub.generate`.
    var base_img = vision.image.decodeDataUri(gpa, payload.image) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            try transport.respondError(req, .bad_request, "invalid or unsupported image (supported: base64 PNG, baseline JPEG, BMP, PPM)");
            return;
        },
    };
    defer if (base_img.pixels.len > 0) base_img.deinit(gpa);

    var scores_buf: [max_clauses]ClauseScore = undefined;
    var score_sum: f64 = 0.0;

    for (payload.clauses, 0..) |clause, idx| {
        const clause_prompt = try formatClausePrompt(ra, clause);
        const parts = [_]tokenizer.ContentPart{
            .image,
            .{ .text = clause_prompt },
        };
        const msgs = [_]tokenizer.ChatMessage{.{
            .role = "user",
            .content = clause_prompt,
            .content_parts = &parts,
        }};

        const prompt_ids = backend.tok().encodeChat(ra, &msgs, .{
            .reasoning_effort = .off,
            .add_generation_prompt = true,
        }) catch {
            try transport.respondError(req, .bad_request, "failed to tokenize clause prompt");
            return;
        };
        if (prompt_ids.len >= backend.maxContext()) {
            try transport.respondError(req, .bad_request, "prompt exceeds max_ctx");
            return;
        }

        const is_last = (idx + 1 == payload.clauses.len);
        var img_slice = [_]vision.RgbImage{if (is_last) blk: {
            const moved = base_img;
            base_img.pixels = &.{};
            break :blk moved;
        } else .{
            .width = base_img.width,
            .height = base_img.height,
            .pixels = try gpa.dupe(u8, base_img.pixels),
        }};
        defer if (img_slice[0].pixels.len > 0) img_slice[0].deinit(gpa);

        const gen_opts: common.GenerateOptions = .{
            .max_tokens = 1,
            .sampling = .{ .temperature = 0.0 },
            .reasoning_effort = .off,
            .cache_policy = if (idx == 0) .normal else .ephemeral,
            .probe_logit_ids = .{ yes_id, no_id },
        };

        const stats = backend.generate(prompt_ids, gen_opts, null, null, &img_slice) catch |err| {
            log.err("vision score #{d} clause {d} failed: {t}", .{ req_id, idx, err });
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                error.EmptyPrompt => "empty prompt",
                else => "vision scoring failed",
            };
            try transport.respondError(req, .bad_request, msg);
            return;
        };

        const logits = stats.probe_logits orelse [2]f32{ 0.0, 0.0 };
        const p_yes = calibrateYesProbability(logits[0], logits[1]);
        scores_buf[idx] = .{
            .clause = clause,
            .p_yes = p_yes,
            .logit_yes = logits[0],
            .logit_no = logits[1],
        };
        score_sum += p_yes;
    }

    const elapsed_ns: u64 = @intCast(@max(@as(i96, 1), t0.untilNow(io, .awake).toNanoseconds()));
    const elapsed_ms: f64 = @as(f64, @floatFromInt(elapsed_ns)) / 1e6;
    const mean_score = score_sum / @as(f64, @floatFromInt(payload.clauses.len));

    const resp_body = try formatScoreResponseJson(
        ra,
        backend.modelName(),
        scores_buf[0..payload.clauses.len],
        mean_score,
        elapsed_ms,
    );
    try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.json_headers });
    log.info(
        "vision score #{d}: clauses={d} mean={d:.4} elapsed={d:.1}ms",
        .{ req_id, payload.clauses.len, mean_score, elapsed_ms },
    );
}

/// Thin shim adapting Qwen4 `LlmBackend` + BPE tokenizer for legacy `handleScore`.
const Qwen4ScoreShim = struct {
    backend: llm_backend.LlmBackend,
    tok_ptr: *const tokenizer.Tokenizer,

    /// Returns the Qwen4 BPE tokenizer.
    pub fn tok(self: Qwen4ScoreShim) *const tokenizer.Tokenizer {
        return self.tok_ptr;
    }

    /// Returns the advertised model identifier.
    pub fn modelName(self: Qwen4ScoreShim) []const u8 {
        return self.backend.modelName();
    }

    /// Returns the maximum context length in tokens.
    pub fn maxContext(self: Qwen4ScoreShim) u32 {
        return self.backend.maxContext();
    }

    /// True when multimodal vision encoding is active.
    pub fn hasVision(self: Qwen4ScoreShim) bool {
        return self.backend.hasVision();
    }

    /// Forwards 1-pass VQAScore generation through `LlmBackend.generate`.
    pub fn generate(
        self: Qwen4ScoreShim,
        prompt_ids: []const u32,
        opts: common.GenerateOptions,
        sink: ?common.DeltaSink,
        session_id: ?scheduler.SessionId,
        raw_images: []vision.RgbImage,
    ) common.Error!common.GenerateStats {
        const stream_sink: ?llm_backend.StreamSink = if (sink) |s| .{
            .ctx = s.ctx,
            .onDeltaFn = s.emitFn,
        } else null;
        return self.backend.generate(.{
            .kind = .chat,
            .prompt_ids = prompt_ids,
            .opts = opts,
            .session_id = session_id,
            .raw_images = raw_images,
        }, stream_sink);
    }
};

/// Unified `POST /v1/vision/score` handler for any `LlmBackend` (`#113`, `#131`).
/// Uses `backend.scoreVision` when implemented (e.g. NemoChonk Pixtral 1-pass VQAScore),
/// or falls back to the Qwen4 BPE `probe_logit_ids` path when `backend.qwen4Tokenizer()` is present.
pub fn handleScoreBackend(
    gpa: Allocator,
    io: std.Io,
    backend: llm_backend.LlmBackend,
    req: *std.http.Server.Request,
    req_id: u64,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    if (!backend.hasVision() or !backend.capabilities().vqa_score) {
        try transport.respondError(req, .not_implemented, "vision scoring requires a vision-enabled backend");
        return;
    }

    if (backend.hasScoreVisionHook()) {
        const t0 = std.Io.Timestamp.now(io, .awake);

        var req_arena = std.heap.ArenaAllocator.init(gpa);
        defer req_arena.deinit();
        const ra = req_arena.allocator();

        const body = (try transport.readBodyOr413(ra, req, false)) orelse return;
        const parsed = parseScoreRequest(ra, body) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidJson => {
                try transport.respondError(req, .bad_request, "invalid JSON payload");
                return;
            },
            error.EmptyImage => {
                try transport.respondError(req, .bad_request, "image must not be empty");
                return;
            },
            error.EmptyClauses => {
                try transport.respondError(req, .bad_request, "clauses must not be empty");
                return;
            },
            error.TooManyClauses => {
                try transport.respondError(req, .bad_request, "clauses exceeds maximum of 32");
                return;
            },
            error.InvalidClause => {
                try transport.respondError(req, .bad_request, "clauses must be non-empty UTF-8 strings");
                return;
            },
        };
        const payload = parsed.value;

        var base_img = vision.image.decodeDataUri(gpa, payload.image) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                try transport.respondError(req, .bad_request, "invalid or unsupported image (supported: base64 PNG, baseline JPEG, BMP, PPM)");
                return;
            },
        };
        defer if (base_img.pixels.len > 0) base_img.deinit(gpa);

        var raw_scores: [max_clauses]llm_backend.VisionClauseScore = undefined;
        backend.scoreVision(ra, &base_img, payload.clauses, raw_scores[0..payload.clauses.len]) catch |err| {
            log.err("vision score #{d} failed: {t}", .{ req_id, err });
            const msg = switch (err) {
                error.ContextExceeded => "prompt exceeds max_ctx",
                error.EmptyPrompt => "empty prompt",
                else => "vision scoring failed",
            };
            try transport.respondError(req, .bad_request, msg);
            return;
        };

        var scores_buf: [max_clauses]ClauseScore = undefined;
        var score_sum: f64 = 0.0;
        for (payload.clauses, 0..) |clause, idx| {
            const rs = raw_scores[idx];
            scores_buf[idx] = .{
                .clause = clause,
                .p_yes = rs.p_yes,
                .logit_yes = rs.logit_yes,
                .logit_no = rs.logit_no,
            };
            score_sum += rs.p_yes;
        }

        const elapsed_ns: u64 = @intCast(@max(@as(i96, 1), t0.untilNow(io, .awake).toNanoseconds()));
        const elapsed_ms: f64 = @as(f64, @floatFromInt(elapsed_ns)) / 1e6;
        const mean_score = score_sum / @as(f64, @floatFromInt(payload.clauses.len));

        const resp_body = try formatScoreResponseJson(
            ra,
            backend.modelName(),
            scores_buf[0..payload.clauses.len],
            mean_score,
            elapsed_ms,
        );
        try req.respond(resp_body, .{ .status = .ok, .extra_headers = &transport.json_headers });
        log.info(
            "vision score #{d}: clauses={d} mean={d:.4} elapsed={d:.1}ms",
            .{ req_id, payload.clauses.len, mean_score, elapsed_ms },
        );
        return;
    }

    if (backend.qwen4Tokenizer()) |tok_ptr| {
        try handleScore(gpa, io, Qwen4ScoreShim{
            .backend = backend,
            .tok_ptr = tok_ptr,
        }, req, req_id);
        return;
    }

    try transport.respondError(req, .not_implemented, "vision scoring is not supported by this backend");
}

test "parseScoreRequest accepts valid payloads and rejects invalid inputs (#113)" {
    const gpa = std.testing.allocator;

    // Valid request with data URI and 2 clauses.
    {
        const parsed = try parseScoreRequest(
            gpa,
            "{\"image\":\"data:image/png;base64,iVBORw0KGgo=\",\"clauses\":[\"Is there a red mug?\",\"Does the sign read 'CAFE'?\"]}",
        );
        defer parsed.deinit();
        try std.testing.expectEqual(@as(usize, 2), parsed.value.clauses.len);
        try std.testing.expectEqualStrings("Is there a red mug?", parsed.value.clauses[0]);
    }

    // Valid request with raw base64.
    {
        const parsed = try parseScoreRequest(gpa, "{\"image\":\"AAAA\",\"clauses\":[\"a cat\"]}");
        defer parsed.deinit();
        try std.testing.expectEqualStrings("AAAA", parsed.value.image);
    }

    // Rejections.
    try std.testing.expectError(error.InvalidJson, parseScoreRequest(gpa, "{not json"));
    try std.testing.expectError(error.EmptyImage, parseScoreRequest(gpa, "{\"image\":\"   \",\"clauses\":[\"ok\"]}"));
    try std.testing.expectError(error.EmptyClauses, parseScoreRequest(gpa, "{\"image\":\"AAAA\",\"clauses\":[]}"));
    try std.testing.expectError(error.InvalidClause, parseScoreRequest(gpa, "{\"image\":\"AAAA\",\"clauses\":[\"ok\",\"  \"]}"));

    // > max_clauses (33) rejected.
    var many: std.ArrayList(u8) = .empty;
    defer many.deinit(gpa);
    try many.appendSlice(gpa, "{\"image\":\"AAAA\",\"clauses\":[");
    for (0..max_clauses + 1) |i| {
        if (i > 0) try many.append(gpa, ',');
        try many.appendSlice(gpa, "\"q\"");
    }
    try many.appendSlice(gpa, "]}");
    try std.testing.expectError(error.TooManyClauses, parseScoreRequest(gpa, many.items));
}

test "calibrateYesProbability is numerically stable and exact (#113)" {
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), calibrateYesProbability(0.0, 0.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), calibrateYesProbability(12.5, 12.5), 1e-12);

    // exp(2) / (exp(2) + 1) = 0.8807970779778823
    try std.testing.expectApproxEqAbs(@as(f64, 0.8807970779778823), calibrateYesProbability(5.0, 3.0), 1e-9);
    // Symmetric negative margin
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 - 0.8807970779778823), calibrateYesProbability(3.0, 5.0), 1e-9);

    // Extreme magnitudes do not overflow to NaN/Inf.
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), calibrateYesProbability(1000.0, -1000.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), calibrateYesProbability(-1000.0, 1000.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), calibrateYesProbability(-1000.0, -1000.0), 1e-12);

    // Non-finite guardrails.
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), calibrateYesProbability(std.math.nan(f32), std.math.nan(f32)), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), calibrateYesProbability(std.math.inf(f32), 0.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), calibrateYesProbability(-std.math.inf(f32), 0.0), 1e-12);
}

test "formatClausePrompt and formatScoreResponseJson emit valid JSON (#113)" {
    const gpa = std.testing.allocator;

    const q = try formatClausePrompt(gpa, "Is there a red mug?");
    defer gpa.free(q);
    try std.testing.expectEqualStrings("Is there a red mug? Answer with only Yes or No.", q);

    const s = try formatClausePrompt(gpa, "a red mug");
    defer gpa.free(s);
    try std.testing.expectEqualStrings("Does this image show: a red mug? Answer with only Yes or No.", s);

    const scores = [_]ClauseScore{
        .{ .clause = "Does the sign read \"CAFE\"?", .p_yes = 0.94, .logit_yes = 3.25, .logit_no = 0.5 },
        .{ .clause = "Is there a dog?", .p_yes = 0.06, .logit_yes = -1.25, .logit_no = 1.5 },
    };
    const json = try formatScoreResponseJson(gpa, "qwen4-35b-a3b", &scores, 0.50, 142.35);
    defer gpa.free(json);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("qwen4-35b-a3b", root.get("model").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), root.get("mean_score").?.float, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 142.35), root.get("elapsed_ms").?.float, 1e-3);
    const arr = root.get("scores").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), arr.len);
    try std.testing.expectEqualStrings("Does the sign read \"CAFE\"?", arr[0].object.get("clause").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 0.94), arr[0].object.get("p_yes").?.float, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 3.25), arr[0].object.get("logit_yes").?.float, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), arr[0].object.get("logit_no").?.float, 1e-4);
}
