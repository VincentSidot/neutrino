//! Unit tests for `TekkenTokenizer` (Tekken v11/v13+/v15 chat formatting, streaming parser,
//! multimodal Pixtral grids, and pre-tokenizer chunking).

const std = @import("std");
const tekken = @import("tekken.zig");
const tool_call_id = @import("tool_call_id.zig");

const Allocator = std.mem.Allocator;
const TekkenTokenizer = tekken.TekkenTokenizer;
const ChatMessage = tekken.ChatMessage;
const ContentPart = tekken.ContentPart;
const ImageGrid = tekken.ImageGrid;
const StreamParser = tekken.StreamParser;
const ParsedToolCall = tekken.ParsedToolCall;

fn buildAsciiTekkenJson(gpa: Allocator, version_json: []const u8) ![]u8 {
    var json_buf: std.ArrayList(u8) = .empty;
    errdefer json_buf.deinit(gpa);
    try json_buf.print(gpa,
        \\{{"config":{{"default_num_special_tokens":40,"default_vocab_size":200{s}}},
        \\"special_tokens":[
        \\  {{"rank":1,"token_str":"<s>","is_control":true}},
        \\  {{"rank":2,"token_str":"</s>","is_control":true}},
        \\  {{"rank":3,"token_str":"[INST]","is_control":true}},
        \\  {{"rank":4,"token_str":"[/INST]","is_control":true}},
        \\  {{"rank":5,"token_str":"[AVAILABLE_TOOLS]","is_control":true}},
        \\  {{"rank":6,"token_str":"[/AVAILABLE_TOOLS]","is_control":true}},
        \\  {{"rank":7,"token_str":"[TOOL_RESULTS]","is_control":true}},
        \\  {{"rank":8,"token_str":"[/TOOL_RESULTS]","is_control":true}},
        \\  {{"rank":9,"token_str":"[TOOL_CALLS]","is_control":true}},
        \\  {{"rank":17,"token_str":"[SYSTEM_PROMPT]","is_control":true}},
        \\  {{"rank":18,"token_str":"[/SYSTEM_PROMPT]","is_control":true}},
        \\  {{"rank":19,"token_str":"[TOOL_CONTENT]","is_control":true}},
        \\  {{"rank":32,"token_str":"[ARGS]","is_control":true}},
        \\  {{"rank":33,"token_str":"[CALL_ID]","is_control":true}},
        \\  {{"rank":34,"token_str":"[THINK]","is_control":false}},
        \\  {{"rank":35,"token_str":"[/THINK]","is_control":false}},
        \\  {{"rank":36,"token_str":"[MODEL_SETTINGS]","is_control":true}},
        \\  {{"rank":37,"token_str":"[/MODEL_SETTINGS]","is_control":true}}
        \\],"vocab":[
    , .{version_json});
    const enc = std.base64.standard.Encoder;
    for (0..128) |b| {
        if (b > 0) try json_buf.append(gpa, ',');
        var b64: [4]u8 = undefined;
        const src = [_]u8{@intCast(b)};
        const s = enc.encode(&b64, &src);
        try json_buf.print(gpa, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, s });
    }
    try json_buf.appendSlice(gpa, "]}");
    return json_buf.toOwnedSlice(gpa);
}

test "TekkenTokenizer parses minimal JSON and round-trips BPE" {
    const gpa = std.testing.allocator;
    const sample =
        \\{
        \\  "config": { "default_num_special_tokens": 40, "default_vocab_size": 50, "version": "v15" },
        \\  "special_tokens": [
        \\    { "rank": 1, "token_str": "<s>", "is_control": true },
        \\    { "rank": 2, "token_str": "</s>", "is_control": true },
        \\    { "rank": 3, "token_str": "[INST]", "is_control": true },
        \\    { "rank": 4, "token_str": "[/INST]", "is_control": true },
        \\    { "rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true },
        \\    { "rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true },
        \\    { "rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true },
        \\    { "rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true },
        \\    { "rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true },
        \\    { "rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true },
        \\    { "rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true },
        \\    { "rank": 19, "token_str": "[TOOL_CONTENT]", "is_control": true },
        \\    { "rank": 32, "token_str": "[ARGS]", "is_control": true },
        \\    { "rank": 33, "token_str": "[CALL_ID]", "is_control": true },
        \\    { "rank": 34, "token_str": "[THINK]", "is_control": false },
        \\    { "rank": 35, "token_str": "[/THINK]", "is_control": false },
        \\    { "rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true },
        \\    { "rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true }
        \\  ],
        \\  "vocab": [
        \\    { "rank": 0, "token_bytes": "aA==" },
        \\    { "rank": 1, "token_bytes": "aQ==" },
        \\    { "rank": 2, "token_bytes": "IA==" },
        \\    { "rank": 3, "token_bytes": "aGk=" }
        \\  ]
        \\}
    ;
    var tok = try TekkenTokenizer.parseSlice(gpa, sample);
    defer tok.deinit();
    try std.testing.expectEqual(@as(u16, 15), tok.version);
    try std.testing.expect(tok.usesV13ToolFormat());

    const ids = try tok.encode(gpa, "hi hi", true);
    defer gpa.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 43, 42, 43 }, ids);

    const dec = try tok.decode(gpa, ids, true);
    defer gpa.free(dec);
    try std.testing.expectEqualStrings("hi hi", dec);
}

test "Tekken v15 and v11 encodeChatMessages emit exact wire structure for two calls and ordered results (#211)" {
    const gpa = std.testing.allocator;
    const v15_json = try buildAsciiTekkenJson(gpa, ",\"version\":\"v15\"");
    defer gpa.free(v15_json);
    const v11_json = try buildAsciiTekkenJson(gpa, ",\"version\":\"v11\"");
    defer gpa.free(v11_json);

    var tok_v15 = try TekkenTokenizer.parseSlice(gpa, v15_json);
    defer tok_v15.deinit();
    try std.testing.expectEqual(@as(u16, 15), tok_v15.version);
    try std.testing.expect(tok_v15.usesV13ToolFormat());

    var tok_v11 = try TekkenTokenizer.parseSlice(gpa, v11_json);
    defer tok_v11.deinit();
    try std.testing.expectEqual(@as(u16, 11), tok_v11.version);
    try std.testing.expect(!tok_v11.usesV13ToolFormat());

    // Two tool calls in one assistant turn, with tool results passed in REVERSE order to
    // verify results are matched and written in the order of the calls (#211).
    const msgs = [_]ChatMessage{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Weather in Paris and Lyon?" },
        .{
            .role = "assistant",
            .reasoning_content = "check both",
            .tool_calls = &.{
                .{ .id = "abc123", .name = "get_weather", .arguments = "{\"city\":\"Paris\"}" },
                .{ .id = "def456", .name = "get_weather", .arguments = "{\"city\":\"Lyon\"}" },
            },
        },
        .{ .role = "tool", .tool_call_id = "def456", .content = "21C clear" },
        .{ .role = "tool", .tool_call_id = "abc123", .content = "18C sunny" },
        .{ .role = "assistant", .content = "Paris 18C, Lyon 21C." },
        .{ .role = "user", .content = "Thanks!" },
    };
    const opts: tekken.ChatOptions = .{
        .reasoning_effort = .xhigh,
        .tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}]",
    };

    // v15 (and v13+): NO [CALL_ID], NO id, NO [TOOL_CONTENT]; results ordered to match calls!
    {
        const ids = try tok_v15.encodeChatMessages(gpa, &msgs, opts);
        defer gpa.free(ids);
        const wire = try tok_v15.decode(gpa, ids, false);
        defer gpa.free(wire);
        try std.testing.expectEqualStrings(
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"max\"}[/MODEL_SETTINGS]" ++
                "[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]" ++
                "[AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}][/AVAILABLE_TOOLS]" ++
                "[INST]Weather in Paris and Lyon?[/INST]" ++
                "[THINK]check both[/THINK]" ++
                "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}" ++
                "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Lyon\"}</s>" ++
                "[TOOL_RESULTS]18C sunny[/TOOL_RESULTS]" ++
                "[TOOL_RESULTS]21C clear[/TOOL_RESULTS]" ++
                "Paris 18C, Lyon 21C.</s>" ++
                "[INST]Thanks![/INST]",
            wire,
        );
    }

    // v11: preserves [CALL_ID]id and [TOOL_CONTENT], also matching call order!
    {
        const ids = try tok_v11.encodeChatMessages(gpa, &msgs, opts);
        defer gpa.free(ids);
        const wire = try tok_v11.decode(gpa, ids, false);
        defer gpa.free(wire);
        try std.testing.expectEqualStrings(
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"max\"}[/MODEL_SETTINGS]" ++
                "[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]" ++
                "[AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}][/AVAILABLE_TOOLS]" ++
                "[INST]Weather in Paris and Lyon?[/INST]" ++
                "[THINK]check both[/THINK]" ++
                "[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{\"city\":\"Paris\"}" ++
                "[TOOL_CALLS]get_weather[CALL_ID]def456[ARGS]{\"city\":\"Lyon\"}</s>" ++
                "[TOOL_RESULTS][CALL_ID]abc123[TOOL_CONTENT]18C sunny[/TOOL_RESULTS]" ++
                "[TOOL_RESULTS][CALL_ID]def456[TOOL_CONTENT]21C clear[/TOOL_RESULTS]" ++
                "Paris 18C, Lyon 21C.</s>" ++
                "[INST]Thanks![/INST]",
            wire,
        );
    }
}

test "Tekken StreamParser splits [THINK], [TOOL_CALLS] native/JSON, and multi-byte UTF-8" {
    const gpa = std.testing.allocator;
    // Build synthetic vocab with raw byte tokens for all 256 byte values (tests split multi-byte UTF-8!).
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(gpa);
    try json_buf.appendSlice(gpa,
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":300,"version":"v15"},
        \\"special_tokens":[
        \\  {"rank":1,"token_str":"<s>","is_control":true},
        \\  {"rank":2,"token_str":"</s>","is_control":true},
        \\  {"rank":9,"token_str":"[TOOL_CALLS]","is_control":true},
        \\  {"rank":32,"token_str":"[ARGS]","is_control":true},
        \\  {"rank":33,"token_str":"[CALL_ID]","is_control":true},
        \\  {"rank":34,"token_str":"[THINK]","is_control":false},
        \\  {"rank":35,"token_str":"[/THINK]","is_control":false}
        \\],"vocab":[
    );
    const enc = std.base64.standard.Encoder;
    for (0..256) |b| {
        if (b > 0) try json_buf.append(gpa, ',');
        var b64: [4]u8 = undefined;
        const src = [_]u8{@intCast(b)};
        const s = enc.encode(&b64, &src);
        try json_buf.print(gpa, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, s });
    }
    try json_buf.appendSlice(gpa, "]}");

    var tok = try TekkenTokenizer.parseSlice(gpa, json_buf.items);
    defer tok.deinit();

    const Sink = struct {
        gpa: Allocator,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,
        calls: std.ArrayList(ParsedToolCall) = .empty,

        fn deinit(self: *@This()) void {
            self.reasoning.deinit(self.gpa);
            self.content.deinit(self.gpa);
            for (self.calls.items) |*c| c.deinit(self.gpa);
            self.calls.deinit(self.gpa);
        }

        fn onR(self: *@This(), s: []const u8) anyerror!void {
            try std.testing.expect(std.unicode.utf8ValidateSlice(s));
            try self.reasoning.appendSlice(self.gpa, s);
        }
        fn onC(self: *@This(), s: []const u8) anyerror!void {
            try std.testing.expect(std.unicode.utf8ValidateSlice(s));
            try self.content.appendSlice(self.gpa, s);
        }
        fn onT(self: *@This(), _: u32, call: *const ParsedToolCall) anyerror!void {
            const id_d = try self.gpa.dupe(u8, call.id);
            errdefer self.gpa.free(id_d);
            const nm_d = try self.gpa.dupe(u8, call.name);
            errdefer self.gpa.free(nm_d);
            const ar_d = try self.gpa.dupe(u8, call.arguments);
            errdefer self.gpa.free(ar_d);
            try self.calls.append(self.gpa, .{ .id = id_d, .name = nm_d, .arguments = ar_d });
        }
    };

    // Case 1: [THINK]café[/THINK]résumé[TOOL_CALLS]ls[CALL_ID]c1[ARGS]{"p":"."}[TOOL_CALLS]pwd[ARGS]{}
    var seq: std.ArrayList(u32) = .empty;
    defer seq.deinit(gpa);
    try seq.append(gpa, tok.think_open_id);
    for ("caf\xc3\xa9") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.think_close_id);
    for ("r\xc3\xa9sum\xc3\xa9") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.tool_calls_id);
    for ("ls") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.call_id_tok);
    for ("c1") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.args_id);
    for ("{\"p\":\".\"}") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.tool_calls_id);
    for ("pwd") |b| try seq.append(gpa, tok.num_special + b);
    try seq.append(gpa, tok.args_id);
    for ("{}") |b| try seq.append(gpa, tok.num_special + b);

    var sink: Sink = .{ .gpa = gpa };
    defer sink.deinit();
    var sp = StreamParser.init(gpa);
    defer sp.deinit();
    for (seq.items) |tid| {
        try sp.feedToken(&tok, tid, &sink, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp.finish(&sink, Sink.onR, Sink.onC, Sink.onT);

    try std.testing.expectEqualStrings("café", sink.reasoning.items);
    try std.testing.expectEqualStrings("résumé", sink.content.items);
    try std.testing.expectEqual(@as(usize, 2), sink.calls.items.len);
    try std.testing.expectEqualStrings("c1", sink.calls.items[0].id);
    try std.testing.expectEqualStrings("ls", sink.calls.items[0].name);
    try std.testing.expectEqualStrings("{\"p\":\".\"}", sink.calls.items[0].arguments);
    try std.testing.expect(tool_call_id.isValidGeneratedId(sink.calls.items[1].id));
    try std.testing.expect(!std.mem.eql(u8, sink.calls.items[0].id, sink.calls.items[1].id));
    try std.testing.expectEqualStrings("pwd", sink.calls.items[1].name);
    try std.testing.expectEqualStrings("{}", sink.calls.items[1].arguments);

    // Case 2: JSON-array fallback `[TOOL_CALLS][{"name":"ping","arguments":{"host":"127.0.0.1"}}]`
    var sink2: Sink = .{ .gpa = gpa };
    defer sink2.deinit();
    var sp2 = StreamParser.init(gpa);
    defer sp2.deinit();
    try sp2.feedToken(&tok, tok.tool_calls_id, &sink2, Sink.onR, Sink.onC, Sink.onT);
    for ("{\"name\":\"ping\",\"arguments\":{\"host\":\"127.0.0.1\"}}") |b| {
        try sp2.feedToken(&tok, tok.num_special + b, &sink2, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp2.finish(&sink2, Sink.onR, Sink.onC, Sink.onT);
    try std.testing.expectEqual(@as(usize, 1), sink2.calls.items.len);
    try std.testing.expectEqualStrings("ping", sink2.calls.items[0].name);
    try std.testing.expectEqualStrings("{\"host\":\"127.0.0.1\"}", sink2.calls.items[0].arguments);

    // Case 3: Malformed Tekken outputs recovered defensively:
    //   (a) Missing [ARGS]: `[TOOL_CALLS]eval{"code":"(+ 10 20)"}`
    //   (b) `?` instead of [CALL_ID]: `[TOOL_CALLS]eval?call_1[ARGS]{"code":"(+ 1 2)"}`
    //   (c) Both missing [CALL_ID] and [ARGS]: `[TOOL_CALLS]eval?call_2{"code":"*1"}`
    var sink3: Sink = .{ .gpa = gpa };
    defer sink3.deinit();
    var sp3 = StreamParser.init(gpa);
    defer sp3.deinit();

    try sp3.feedToken(&tok, tok.tool_calls_id, &sink3, Sink.onR, Sink.onC, Sink.onT);
    for ("eval{\"code\":\"(+ 10 20)\"}") |b| {
        try sp3.feedToken(&tok, tok.num_special + b, &sink3, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp3.feedToken(&tok, tok.tool_calls_id, &sink3, Sink.onR, Sink.onC, Sink.onT);
    for ("eval?call_1") |b| {
        try sp3.feedToken(&tok, tok.num_special + b, &sink3, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp3.feedToken(&tok, tok.args_id, &sink3, Sink.onR, Sink.onC, Sink.onT);
    for ("{\"code\":\"(+ 1 2)\"}") |b| {
        try sp3.feedToken(&tok, tok.num_special + b, &sink3, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp3.feedToken(&tok, tok.tool_calls_id, &sink3, Sink.onR, Sink.onC, Sink.onT);
    for ("eval?call_2{\"code\":\"*1\"}") |b| {
        try sp3.feedToken(&tok, tok.num_special + b, &sink3, Sink.onR, Sink.onC, Sink.onT);
    }
    try sp3.finish(&sink3, Sink.onR, Sink.onC, Sink.onT);

    try std.testing.expectEqual(@as(usize, 3), sink3.calls.items.len);
    try std.testing.expectEqualStrings("eval", sink3.calls.items[0].name);
    try std.testing.expect(tool_call_id.isValidGeneratedId(sink3.calls.items[0].id));
    try std.testing.expectEqualStrings("{\"code\":\"(+ 10 20)\"}", sink3.calls.items[0].arguments);
    try std.testing.expectEqualStrings("eval", sink3.calls.items[1].name);
    try std.testing.expectEqualStrings("call_1", sink3.calls.items[1].id);
    try std.testing.expectEqualStrings("{\"code\":\"(+ 1 2)\"}", sink3.calls.items[1].arguments);
    try std.testing.expectEqualStrings("eval", sink3.calls.items[2].name);
    try std.testing.expectEqualStrings("call_2", sink3.calls.items[2].id);
    try std.testing.expectEqualStrings("{\"code\":\"*1\"}", sink3.calls.items[2].arguments);

    // Case 4: Failing onToolCall callback (e.g., SSE client disconnect / BrokenPipe) must NOT double-free!
    const FailSink = struct {
        attempts: u32 = 0,
        fn onR(_: *@This(), _: []const u8) anyerror!void {
            // Ignored during tool-call disconnect test.
        }
        fn onC(_: *@This(), _: []const u8) anyerror!void {
            // Ignored during tool-call disconnect test.
        }
        fn onT(self: *@This(), _: u32, _: *const ParsedToolCall) anyerror!void {
            self.attempts += 1;
            return error.BrokenPipe;
        }
    };
    var fail_sink: FailSink = .{};
    var sp4 = StreamParser.init(gpa);
    defer sp4.deinit();
    try sp4.feedToken(&tok, tok.tool_calls_id, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    for ("eval") |b| try sp4.feedToken(&tok, tok.num_special + b, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    try sp4.feedToken(&tok, tok.args_id, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    for ("{\"code\":\"1\"}") |b| try sp4.feedToken(&tok, tok.num_special + b, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    try std.testing.expectError(error.BrokenPipe, sp4.finish(&fail_sink, FailSink.onR, FailSink.onC, FailSink.onT));

    var sp5 = StreamParser.init(gpa);
    defer sp5.deinit();
    try sp5.feedToken(&tok, tok.tool_calls_id, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    for ("{\"name\":\"eval\",\"arguments\":{\"code\":\"1\"}}") |b| {
        try sp5.feedToken(&tok, tok.num_special + b, &fail_sink, FailSink.onR, FailSink.onC, FailSink.onT);
    }
    try std.testing.expectError(error.BrokenPipe, sp5.finish(&fail_sink, FailSink.onR, FailSink.onC, FailSink.onT));
}

test "TekkenTokenizer encodeChatMultimodal and expandImagePlaceholders emit exact Pixtral 2D grid" {
    const gpa = std.testing.allocator;
    const sample =
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":50,"version":"v15"},
        \\"special_tokens":[
        \\  {"rank":1,"token_str":"<s>","is_control":true},
        \\  {"rank":2,"token_str":"</s>","is_control":true},
        \\  {"rank":3,"token_str":"[INST]","is_control":true},
        \\  {"rank":4,"token_str":"[/INST]","is_control":true},
        \\  {"rank":10,"token_str":"[IMG]","is_control":true},
        \\  {"rank":12,"token_str":"[IMG_BREAK]","is_control":true},
        \\  {"rank":13,"token_str":"[IMG_END]","is_control":true},
        \\  {"rank":36,"token_str":"[MODEL_SETTINGS]","is_control":true},
        \\  {"rank":37,"token_str":"[/MODEL_SETTINGS]","is_control":true}
        \\],"vocab":[
        \\  {"rank":0,"token_bytes":"aA=="},
        \\  {"rank":1,"token_bytes":"aQ=="},
        \\  {"rank":2,"token_bytes":"aGk="}
        \\]}
    ;
    var tok = try TekkenTokenizer.parseSlice(gpa, sample);
    defer tok.deinit();

    const parts = [_]ContentPart{
        .image,
        .{ .text = "hi" },
    };
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content_parts = &parts },
    };
    const grids = [_]ImageGrid{.{ .nx = 3, .ny = 2 }};

    // 1. Direct grid expansion via encodeChatMultimodal.
    const direct = try tok.encodeChatMultimodal(gpa, &msgs, .{
        .reasoning_effort = .off,
        .image_grids = &grids,
    });
    defer gpa.free(direct);

    // 2. Placeholder mode followed by expandImagePlaceholders (serve path).
    const ph = try tok.encodeChatMessages(gpa, &msgs, .{
        .reasoning_effort = .off,
    });
    defer gpa.free(ph);
    const expanded = try tok.expandImagePlaceholders(gpa, ph, &grids);
    defer gpa.free(expanded);

    try std.testing.expectEqualSlices(u32, direct, expanded);

    // Verify exact 2x3 Pixtral layout inside [INST] ... [/INST]:
    // [IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END]
    const inst_pos = std.mem.findScalar(u32, direct, tok.inst_open_id).?;
    const expected_grid = [_]u32{ 10, 10, 10, 12, 10, 10, 10, 13 };
    try std.testing.expectEqualSlices(u32, &expected_grid, direct[inst_pos + 1 ..][0..expected_grid.len]);
}

test "Tekken v15 nextChunkEnd merges space+punct, splits camelCase, and preserves double-space distinction" {
    const collect = struct {
        fn run(gpa: Allocator, s: []const u8) ![]const []const u8 {
            var chunks: std.ArrayList([]const u8) = .empty;
            errdefer chunks.deinit(gpa);
            var pos: usize = 0;
            while (pos < s.len) {
                const end = tekken.nextChunkEnd(s, pos);
                try std.testing.expect(end > pos);
                try chunks.append(gpa, s[pos..end]);
                pos = end;
            }
            return chunks.toOwnedSlice(gpa);
        }
    }.run;

    const gpa = std.testing.allocator;

    // 1. Single space vs double space before punctuation (regression for spurious "  " in tool calls).
    {
        const c1 = try collect(gpa, "end = s.index('void learnLook( const Ped& p, int index);', start)\n");
        defer gpa.free(c1);
        const exp1 = [_][]const u8{
            "end",  " =",     " s",   ".index", "('", "void", " learn", "Look",
            "(",    " const", " Ped", "&",      " p", ",",    " int",   " index",
            ");',", " start", ")\n",
        };
        try std.testing.expectEqual(exp1.len, c1.len);
        for (exp1, c1) |e, a| try std.testing.expectEqualStrings(e, a);
    }
    {
        const c2 = try collect(gpa, "end  =");
        defer gpa.free(c2);
        try std.testing.expectEqual(@as(usize, 3), c2.len);
        try std.testing.expectEqualStrings("end", c2[0]);
        try std.testing.expectEqualStrings(" ", c2[1]);
        try std.testing.expectEqualStrings(" =", c2[2]);
    }

    // 2. Shell command with space+quotes / space+flags / space+path.
    {
        const c3 = try collect(gpa, "printf '%s' -n /tmp");
        defer gpa.free(c3);
        const exp3 = [_][]const u8{ "printf", " '%", "s", "'", " -", "n", " /", "tmp" };
        try std.testing.expectEqual(exp3.len, c3.len);
        for (exp3, c3) |e, a| try std.testing.expectEqualStrings(e, a);
    }

    // 3. Indentation before punctuation, trailing newlines, right-grouped digits, and French UTF-8.
    {
        const c4 = try collect(gpa, "    = 12345\nfoo:\nÉté L’API");
        defer gpa.free(c4);
        const exp4 = [_][]const u8{ "   ", " =", " ", "12", "345", "\n", "foo", ":\n", "Été", " L", "’API" };
        try std.testing.expectEqual(exp4.len, c4.len);
        for (exp4, c4) |e, a| try std.testing.expectEqualStrings(e, a);
    }
}

test "Tekken tool message images expand in order and mismatch errors (#194, #211)" {
    const gpa = std.testing.allocator;
    const sample =
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":50,"version":"v15"},"special_tokens":[
        \\{"rank":1,"token_str":"<s>"},{"rank":2,"token_str":"</s>"},{"rank":3,"token_str":"[INST]"},
        \\{"rank":4,"token_str":"[/INST]"},{"rank":7,"token_str":"[TOOL_RESULTS]"},{"rank":8,"token_str":"[/TOOL_RESULTS]"},
        \\{"rank":10,"token_str":"[IMG]"},{"rank":12,"token_str":"[IMG_BREAK]"},{"rank":13,"token_str":"[IMG_END]"},
        \\{"rank":19,"token_str":"[TOOL_CONTENT]"},{"rank":33,"token_str":"[CALL_ID]"},{"rank":36,"token_str":"[MODEL_SETTINGS]"},{"rank":37,"token_str":"[/MODEL_SETTINGS]"}
        \\],"vocab":[{"rank":0,"token_bytes":"aA=="},{"rank":1,"token_bytes":"aQ=="}]}
    ;
    var tok = try TekkenTokenizer.parseSlice(gpa, sample);
    defer tok.deinit();

    const t_parts = [_]ContentPart{ .{ .text = "h" }, .image };
    const u_parts = [_]ContentPart{ .image, .{ .text = "i" } };
    const msgs = [_]ChatMessage{
        .{ .role = "tool", .tool_call_id = "h", .content_parts = &t_parts },
        .{ .role = "user", .content_parts = &u_parts },
    };
    const ph = try tok.encodeChatMessages(gpa, &msgs, .{ .reasoning_effort = .off });
    defer gpa.free(ph);
    const grids = [_]ImageGrid{ .{ .nx = 2, .ny = 1 }, .{ .nx = 1, .ny = 2 } };
    const exp = try tok.expandImagePlaceholders(gpa, ph, &grids);
    defer gpa.free(exp);
    const direct = try tok.encodeChatMessages(gpa, &msgs, .{ .reasoning_effort = .off, .image_grids = &grids });
    defer gpa.free(direct);
    try std.testing.expectEqualSlices(u32, direct, exp);
    // v15 tool grid [10, 10, 13] appears inside [TOOL_RESULTS]h...[/TOOL_RESULTS] (no [TOOL_CONTENT] / [CALL_ID]), before user grid [10, 12, 10, 13].
    const p_tool = std.mem.find(u32, exp, &.{ 7, 40, 10, 10, 13, 8 }) orelse return error.TestUnexpectedResult;
    const p_user = std.mem.find(u32, exp, &.{ 3, 10, 12, 10, 13, 41, 4 }) orelse return error.TestUnexpectedResult;
    try std.testing.expect(p_tool < p_user);
    // Mismatch (1 grid for 2 placeholders or 3 grids for 2 placeholders) must error, never silently shift.
    try std.testing.expectError(error.ImageCountMismatch, tok.expandImagePlaceholders(gpa, ph, grids[0..1]));
    try std.testing.expectError(error.ImageCountMismatch, tok.encodeChatMessages(gpa, &msgs, .{ .reasoning_effort = .off, .image_grids = grids[0..1] }));
}
