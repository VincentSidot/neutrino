//! OpenAI-compatible `POST /v1/embeddings` and `POST /v1/rerank` HTTP handlers
//! backed by `rag.Qwen3RagEngine` (`0 MiB` VRAM at rest under `VramArbiter`, `#145`).

const std = @import("std");
const log = std.log.scoped(.rag);
const rag = @import("rag");
const openai = @import("openai.zig");
const transport = @import("http_transport.zig");

const Allocator = std.mem.Allocator;

/// Maximum accepted JSON request body for `/v1/embeddings` and `/v1/rerank` (16 MiB).
pub const max_rag_body_bytes: usize = 16 << 20;
/// Maximum number of texts/documents accepted in a single RAG batch call.
pub const max_rag_batch_items: usize = 512;

/// Runtime handle exposing optional local embedding and reranking engines.
pub const RagContext = struct {
    /// Optional `Qwen3-Embedding-0.6B` engine (`null` if `--embed-model` was not passed).
    embed: ?*rag.Qwen3RagEngine = null,
    /// Optional `Qwen3-Reranker-0.6B` engine (`null` if `--rerank-model` was not passed).
    rerank: ?*rag.Qwen3RagEngine = null,

    /// True if embedding generation is configured.
    pub fn hasEmbed(self: RagContext) bool {
        return self.embed != null;
    }

    /// True if cross-encoder reranking is configured.
    pub fn hasRerank(self: RagContext) bool {
        return self.rerank != null;
    }
};

const ParsedEmbedRequest = struct {
    inputs: []const []const u8,
    dimensions: ?u32 = null,
};

const ParsedRerankRequest = struct {
    query: []const u8,
    documents: []const []const u8,
    instruction: ?[]const u8 = null,
    top_n: ?usize = null,
    return_documents: bool = false,
};

/// Parses an OpenAI `POST /v1/embeddings` JSON payload (`input` string or string array).
pub fn parseEmbedRequest(ra: Allocator, body: []const u8) error{ InvalidJson, InvalidInput, OutOfMemory }!ParsedEmbedRequest {
    const parsed = std.json.parseFromSlice(std.json.Value, ra, body, .{}) catch return error.InvalidJson;
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidJson,
    };

    const inp = obj.get("input") orelse return error.InvalidInput;
    var inputs: std.ArrayList([]const u8) = .empty;
    errdefer inputs.deinit(ra);

    switch (inp) {
        .string => |s| {
            if (s.len == 0) return error.InvalidInput;
            try inputs.append(ra, s);
        },
        .array => |arr| {
            if (arr.items.len == 0 or arr.items.len > max_rag_batch_items) return error.InvalidInput;
            for (arr.items) |it| {
                switch (it) {
                    .string => |s| {
                        if (s.len == 0) return error.InvalidInput;
                        try inputs.append(ra, s);
                    },
                    else => return error.InvalidInput,
                }
            }
        },
        else => return error.InvalidInput,
    }

    var dimensions: ?u32 = null;
    if (obj.get("dimensions")) |dv| {
        switch (dv) {
            .integer => |n| {
                if (n <= 0 or n > 65536) return error.InvalidInput;
                dimensions = @intCast(n);
            },
            .null => {},
            else => return error.InvalidInput,
        }
    }

    return .{
        .inputs = try inputs.toOwnedSlice(ra),
        .dimensions = dimensions,
    };
}

/// Parses a `POST /v1/rerank` JSON payload (`query`, `documents`, optional `instruction`/`top_n`/`return_documents`).
pub fn parseRerankRequest(ra: Allocator, body: []const u8) error{ InvalidJson, InvalidInput, OutOfMemory }!ParsedRerankRequest {
    const parsed = std.json.parseFromSlice(std.json.Value, ra, body, .{}) catch return error.InvalidJson;
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidJson,
    };

    const query = switch (obj.get("query") orelse return error.InvalidInput) {
        .string => |s| s,
        else => return error.InvalidInput,
    };
    if (query.len == 0) return error.InvalidInput;

    const docs_val = obj.get("documents") orelse return error.InvalidInput;
    const docs_arr = switch (docs_val) {
        .array => |a| a.items,
        else => return error.InvalidInput,
    };
    if (docs_arr.len == 0 or docs_arr.len > max_rag_batch_items) return error.InvalidInput;

    var docs: std.ArrayList([]const u8) = .empty;
    errdefer docs.deinit(ra);
    for (docs_arr) |it| {
        switch (it) {
            .string => |s| try docs.append(ra, s),
            .object => |do| {
                const txt = switch (do.get("text") orelse return error.InvalidInput) {
                    .string => |s| s,
                    else => return error.InvalidInput,
                };
                try docs.append(ra, txt);
            },
            else => return error.InvalidInput,
        }
    }

    var instruction: ?[]const u8 = null;
    if (obj.get("instruction")) |iv| {
        switch (iv) {
            .string => |s| instruction = s,
            .null => {},
            else => return error.InvalidInput,
        }
    }

    var top_n: ?usize = null;
    if (obj.get("top_n")) |tv| {
        switch (tv) {
            .integer => |n| {
                if (n <= 0) return error.InvalidInput;
                top_n = @intCast(n);
            },
            .null => {},
            else => return error.InvalidInput,
        }
    }

    var return_documents = false;
    if (obj.get("return_documents")) |rv| {
        switch (rv) {
            .bool => |b| return_documents = b,
            .null => {},
            else => return error.InvalidInput,
        }
    }

    return .{
        .query = query,
        .documents = try docs.toOwnedSlice(ra),
        .instruction = instruction,
        .top_n = top_n,
        .return_documents = return_documents,
    };
}

/// Formats an OpenAI-compatible `POST /v1/embeddings` JSON response body.
pub fn formatEmbedResponse(gpa: Allocator, model_id: []const u8, res: rag.EmbedResult) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"object\":\"list\",\"data\":[");
    const dim: usize = res.dim;
    for (0..res.n_texts) |i| {
        if (i > 0) try out.append(gpa, ',');
        try out.print(gpa, "{{\"object\":\"embedding\",\"index\":{d},\"embedding\":[", .{i});
        const vec = res.vectors[i * dim ..][0..dim];
        for (vec, 0..) |v, j| {
            if (j > 0) try out.append(gpa, ',');
            try out.print(gpa, "{d:.6}", .{v});
        }
        try out.appendSlice(gpa, "]}");
    }
    try out.appendSlice(gpa, "],\"model\":");
    try openai.appendJsonString(gpa, &out, model_id);
    try out.print(
        gpa,
        ",\"usage\":{{\"prompt_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"elapsed_ms\":{d:.2}}}}}\n",
        .{ res.total_tokens, res.total_tokens, res.elapsed_ms },
    );
    return out.toOwnedSlice(gpa);
}

/// Formats a `POST /v1/rerank` JSON response body.
pub fn formatRerankResponse(
    gpa: Allocator,
    model_id: []const u8,
    docs: []const []const u8,
    return_documents: bool,
    res: rag.RerankResult,
) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"model\":");
    try openai.appendJsonString(gpa, &out, model_id);
    try out.appendSlice(gpa, ",\"results\":[");
    for (res.items, 0..) |it, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.print(gpa, "{{\"index\":{d},\"relevance_score\":{d:.6}", .{ it.index, it.relevance_score });
        if (return_documents and it.index < docs.len) {
            try out.appendSlice(gpa, ",\"document\":{\"text\":");
            try openai.appendJsonString(gpa, &out, docs[it.index]);
            try out.append(gpa, '}');
        }
        try out.append(gpa, '}');
    }
    try out.print(
        gpa,
        "],\"usage\":{{\"total_tokens\":{d}}},\"timings\":{{\"elapsed_ms\":{d:.2}}}}}\n",
        .{ res.total_tokens, res.elapsed_ms },
    );
    return out.toOwnedSlice(gpa);
}

/// Handles `POST /v1/embeddings` (`#145`).
pub fn handleEmbeddings(
    gpa: Allocator,
    ctx: RagContext,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const eng = ctx.embed orelse {
        try transport.respondError(req, .service_unavailable, "embeddings engine not configured (pass --embed-model <dir>)");
        return;
    };

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ra = arena.allocator();

    const body_opt = transport.readBodyLimited(ra, req, max_rag_body_bytes) catch {
        try transport.respondError(req, .bad_request, "failed to read embeddings request body");
        return;
    };
    const body = body_opt orelse {
        try transport.respondError(req, .payload_too_large, "embeddings request body exceeds 16 MiB limit");
        return;
    };

    const parsed = parseEmbedRequest(ra, body) catch {
        try transport.respondError(req, .bad_request, "invalid /v1/embeddings JSON (requires non-empty input string or string array)");
        return;
    };

    var res = eng.embedTexts(gpa, parsed.inputs, parsed.dimensions) catch |err| {
        log.err("embeddings inference failed: {t}", .{err});
        const status: std.http.Status = switch (err) {
            error.InvalidInput => .bad_request,
            error.VramLimitExceeded => .service_unavailable,
            else => .internal_server_error,
        };
        try transport.respondError(req, status, "embeddings inference failed");
        return;
    };
    defer res.deinit(gpa);

    const resp = try formatEmbedResponse(gpa, eng.model_id, res);
    defer gpa.free(resp);
    try req.respond(resp, .{ .status = .ok, .extra_headers = &transport.json_headers });
}

/// Handles `POST /v1/rerank` (`#145`).
pub fn handleRerank(
    gpa: Allocator,
    ctx: RagContext,
    req: *std.http.Server.Request,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error || std.Io.Reader.LimitedAllocError)!void {
    const eng = ctx.rerank orelse {
        try transport.respondError(req, .service_unavailable, "rerank engine not configured (pass --rerank-model <dir>)");
        return;
    };

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const ra = arena.allocator();

    const body_opt = transport.readBodyLimited(ra, req, max_rag_body_bytes) catch {
        try transport.respondError(req, .bad_request, "failed to read rerank request body");
        return;
    };
    const body = body_opt orelse {
        try transport.respondError(req, .payload_too_large, "rerank request body exceeds 16 MiB limit");
        return;
    };

    const parsed = parseRerankRequest(ra, body) catch {
        try transport.respondError(req, .bad_request, "invalid /v1/rerank JSON (requires query and non-empty documents array)");
        return;
    };

    var res = eng.rerank(gpa, parsed.query, parsed.documents, parsed.instruction, parsed.top_n) catch |err| {
        log.err("rerank inference failed: {t}", .{err});
        const status: std.http.Status = switch (err) {
            error.InvalidInput => .bad_request,
            error.VramLimitExceeded => .service_unavailable,
            else => .internal_server_error,
        };
        try transport.respondError(req, status, "rerank inference failed");
        return;
    };
    defer res.deinit(gpa);

    const resp = try formatRerankResponse(gpa, eng.model_id, parsed.documents, parsed.return_documents, res);
    defer gpa.free(resp);
    try req.respond(resp, .{ .status = .ok, .extra_headers = &transport.json_headers });
}

test "parseEmbedRequest accepts string and string array" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ra = arena.allocator();

    const p1 = try parseEmbedRequest(ra, "{\"input\":\"hello world\",\"dimensions\":256}");
    try std.testing.expectEqual(@as(usize, 1), p1.inputs.len);
    try std.testing.expectEqualStrings("hello world", p1.inputs[0]);
    try std.testing.expectEqual(@as(?u32, 256), p1.dimensions);

    const p2 = try parseEmbedRequest(ra, "{\"input\":[\"a\",\"b\"]}");
    try std.testing.expectEqual(@as(usize, 2), p2.inputs.len);
    try std.testing.expectEqualStrings("b", p2.inputs[1]);
}

test "parseRerankRequest accepts string and object documents" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const ra = arena.allocator();

    const p = try parseRerankRequest(ra, "{\"query\":\"sealkv\",\"documents\":[\"doc1\",{\"text\":\"doc2\"}],\"top_n\":1,\"return_documents\":true}");
    try std.testing.expectEqualStrings("sealkv", p.query);
    try std.testing.expectEqual(@as(usize, 2), p.documents.len);
    try std.testing.expectEqualStrings("doc2", p.documents[1]);
    try std.testing.expectEqual(@as(?usize, 1), p.top_n);
    try std.testing.expect(p.return_documents);
}

test "formatEmbedResponse and formatRerankResponse emit valid JSON" {
    const gpa = std.testing.allocator;
    const vecs = [_]f32{ 0.6, 0.8 };
    const emb_json = try formatEmbedResponse(gpa, "qwen3-embed", .{
        .vectors = @constCast(&vecs),
        .n_texts = 1,
        .dim = 2,
        .total_tokens = 5,
        .elapsed_ms = 1.25,
    });
    defer gpa.free(emb_json);
    const parsed_e = try std.json.parseFromSlice(std.json.Value, gpa, emb_json, .{});
    defer parsed_e.deinit();
    try std.testing.expectEqualStrings("list", parsed_e.value.object.get("object").?.string);

    const items = [_]rag.RerankItem{.{ .index = 1, .relevance_score = 0.99, .logit_yes = 10.0, .logit_no = 5.0 }};
    const docs = [_][]const u8{ "d0", "d1" };
    const rr_json = try formatRerankResponse(gpa, "qwen3-rerank", &docs, true, .{
        .items = @constCast(&items),
        .total_tokens = 42,
        .elapsed_ms = 4.5,
    });
    defer gpa.free(rr_json);
    const parsed_r = try std.json.parseFromSlice(std.json.Value, gpa, rr_json, .{});
    defer parsed_r.deinit();
    try std.testing.expectEqual(@as(i64, 1), parsed_r.value.object.get("results").?.array.items[0].object.get("index").?.integer);
}
