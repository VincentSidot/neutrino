//! OpenAI-compatible Tool Calling formatter and streaming parser for Qwen4
//! (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`)
//! with automatic JSON fallback (`<tool_call>{"name":...,"arguments":...}</tool_call>`).

const std = @import("std");
const tokenizer = @import("tokenizer");
const Allocator = std.mem.Allocator;

/// A parsed function tool call ready for OpenAI `tool_calls` JSON serialization.
pub const ToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,

    /// Releases owned `id`, `name`, and `arguments` slices.
    pub fn deinit(self: *ToolCall, gpa: Allocator) void {
        gpa.free(self.id);
        gpa.free(self.name);
        gpa.free(self.arguments);
    }
};

/// Input representation of an assistant history tool call (from OpenAI request JSON).
pub const HistoryToolCall = struct {
    name: []const u8,
    arguments_json: []const u8,
};

const open_tag = "<tool_call>";
const close_tag = "</tool_call>";

/// Renders the exact Qwen4 `# Tools` system-prompt section from a slice of
/// OpenAI `tools` JSON values (`[{"type":"function","function":{...}}, ...]`).
pub fn formatToolsSection(gpa: Allocator, tools: []const std.json.Value) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(
        gpa,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" ++
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for (tools) |tool| {
        const rendered = try std.json.Stringify.valueAlloc(gpa, tool, .{});
        defer gpa.free(rendered);
        try out.appendSlice(gpa, rendered);
        try out.append(gpa, '\n');
    }
    try out.appendSlice(
        gpa,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n" ++
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    return out.toOwnedSlice(gpa);
}

/// Renders one historical tool call's inner XML body (without the outer
/// `<tool_call>` / `</tool_call>` wrapper) so `Tokenizer.encodeChat` can emit
/// native control token IDs for the delimiters while keeping untrusted argument
/// bytes plain-encoded (`#62` / `#66`).
pub fn formatHistoryToolCallBody(gpa: Allocator, call: HistoryToolCall) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, "\n<function=");
    try out.appendSlice(gpa, call.name);
    try out.appendSlice(gpa, ">\n");

    const trimmed_args = std.mem.trim(u8, call.arguments_json, " \t\r\n");
    if (trimmed_args.len > 0) {
        if (std.json.parseFromSlice(std.json.Value, gpa, trimmed_args, .{})) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                var it = parsed.value.object.iterator();
                while (it.next()) |entry| {
                    try out.appendSlice(gpa, "<parameter=");
                    try out.appendSlice(gpa, entry.key_ptr.*);
                    try out.appendSlice(gpa, ">\n");
                    switch (entry.value_ptr.*) {
                        .string => |s| try out.appendSlice(gpa, s),
                        else => |v| {
                            const js = try std.json.Stringify.valueAlloc(gpa, v, .{});
                            defer gpa.free(js);
                            try out.appendSlice(gpa, js);
                        },
                    }
                    try out.appendSlice(gpa, "\n</parameter>\n");
                }
            }
        } else |_| {
            // Ignore malformed historical arguments JSON; emit empty parameter list.
        }
    }
    try out.appendSlice(gpa, "</function>\n");
    return out.toOwnedSlice(gpa);
}

/// Renders assistant history `tool_calls` into Qwen4's native `<tool_call>` XML
/// representation so multi-turn agent loops match training format exactly.
pub fn formatHistoryToolCalls(gpa: Allocator, calls: []const HistoryToolCall) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    for (calls) |call| {
        try out.appendSlice(gpa, open_tag);
        const body = try formatHistoryToolCallBody(gpa, call);
        defer gpa.free(body);
        try out.appendSlice(gpa, body);
        try out.appendSlice(gpa, close_tag);
    }
    return out.toOwnedSlice(gpa);
}

/// Parses the body inside `<tool_call> ... </tool_call>` (either Qwen4 XML
/// `<function=name><parameter=k>v</parameter></function>` or JSON
/// `{"name": "...", "arguments": {...}}`) into a `ToolCall`.
pub fn parseToolCallBody(gpa: Allocator, raw_body: []const u8, call_seq: u32) Allocator.Error!?ToolCall {
    return parseToolCallBodyWithTools(gpa, raw_body, call_seq, null);
}

/// Same as `parseToolCallBody`, additionally consulting optional OpenAI `tools`
/// JSON schemas so declared `"string"` parameters are never coerced into
/// numbers or booleans (`#62`).
pub fn parseToolCallBodyWithTools(
    gpa: Allocator,
    raw_body: []const u8,
    call_seq: u32,
    tools: ?[]const std.json.Value,
) Allocator.Error!?ToolCall {
    var local_gen = tokenizer.ToolCallIdGen.init(call_seq);
    defer local_gen.deinit(gpa);
    return parseToolCallBodyWithIdGen(gpa, raw_body, &local_gen, tools);
}

/// Same as `parseToolCallBodyWithTools`, using a shared `ToolCallIdGen` so tool-call
/// IDs stay unique across the entire conversation (`#195`).
pub fn parseToolCallBodyWithIdGen(
    gpa: Allocator,
    raw_body: []const u8,
    id_gen: *tokenizer.ToolCallIdGen,
    tools: ?[]const std.json.Value,
) Allocator.Error!?ToolCall {
    var body = std.mem.trim(u8, raw_body, " \t\r\n");
    if (body.len == 0) return null;

    if (std.mem.find(u8, body, "<function=")) |fn_pos| {
        return parseXmlToolCall(gpa, body[fn_pos..], id_gen, tools);
    }
    // Tolerate optional Markdown code fences (e.g. ```json\n{...}\n```) around JSON tool calls.
    if (std.mem.startsWith(u8, body, "```")) {
        if (std.mem.findScalar(u8, body, '\n')) |nl| {
            var inner = body[nl + 1 ..];
            if (std.mem.endsWith(u8, inner, "```")) {
                inner = inner[0 .. inner.len - 3];
            }
            body = std.mem.trim(u8, inner, " \t\r\n");
        }
    }
    if (body.len > 0 and body[0] == '{') {
        return parseJsonToolCall(gpa, body, id_gen);
    }
    return null;
}

const ParamSchemaType = enum {
    string,
    non_string,
    unknown,
};

fn lookupParamSchemaType(tools: ?[]const std.json.Value, fn_name: []const u8, param_name: []const u8) ParamSchemaType {
    const tool_list = tools orelse return .unknown;
    for (tool_list) |tool| {
        if (tool != .object) continue;
        const fn_obj = if (tool.object.get("function")) |fv|
            (if (fv == .object) fv.object else continue)
        else
            tool.object;
        const name_v = fn_obj.get("name") orelse continue;
        if (name_v != .string or !std.mem.eql(u8, name_v.string, fn_name)) continue;
        const params_v = fn_obj.get("parameters") orelse return .unknown;
        if (params_v != .object) return .unknown;
        const props_v = params_v.object.get("properties") orelse return .unknown;
        if (props_v != .object) return .unknown;
        const prop_v = props_v.object.get(param_name) orelse return .unknown;
        if (prop_v != .object) return .unknown;
        const type_v = prop_v.object.get("type") orelse return .unknown;
        if (type_v != .string) return .unknown;
        if (std.mem.eql(u8, type_v.string, "string")) return .string;
        if (std.mem.eql(u8, type_v.string, "integer") or
            std.mem.eql(u8, type_v.string, "number") or
            std.mem.eql(u8, type_v.string, "boolean") or
            std.mem.eql(u8, type_v.string, "array") or
            std.mem.eql(u8, type_v.string, "object"))
        {
            return .non_string;
        }
        return .unknown;
    }
    return .unknown;
}

fn parseXmlToolCall(
    gpa: Allocator,
    s: []const u8,
    id_gen: *tokenizer.ToolCallIdGen,
    tools: ?[]const std.json.Value,
) Allocator.Error!?ToolCall {
    const prefix = "<function=";
    if (!std.mem.startsWith(u8, s, prefix)) return null;
    const after_prefix = s[prefix.len..];
    const gt_idx = std.mem.findScalar(u8, after_prefix, '>') orelse return null;
    const fn_name = std.mem.trim(u8, after_prefix[0..gt_idx], " \t\r\n");
    if (fn_name.len == 0) return null;

    const rest_all = after_prefix[gt_idx + 1 ..];
    // Require closing `</function>` so a truncated tool call is never executed (#62).
    const end_fn = std.mem.find(u8, rest_all, "</function>") orelse return null;
    var cursor = rest_all[0..end_fn];

    var args_json: std.ArrayList(u8) = .empty;
    defer args_json.deinit(gpa);
    var seen_names: std.ArrayList([]const u8) = .empty;
    defer seen_names.deinit(gpa);

    try args_json.append(gpa, '{');
    var first = true;

    const param_open = "<parameter=";
    const param_close = "</parameter>";
    while (std.mem.find(u8, cursor, param_open)) |p_pos| {
        const after_p = cursor[p_pos + param_open.len ..];
        const p_gt = std.mem.findScalar(u8, after_p, '>') orelse return null;
        const p_name = std.mem.trim(u8, after_p[0..p_gt], " \t\r\n");
        if (p_name.len == 0) return null;
        const val_start = after_p[p_gt + 1 ..];
        // Require closing `</parameter>` so an unterminated argument is rejected (#62).
        const p_end = std.mem.find(u8, val_start, param_close) orelse return null;
        var val_raw = val_start[0..p_end];
        // Strip at most one leading and one trailing newline added by the template.
        if (val_raw.len > 0 and val_raw[0] == '\n') val_raw = val_raw[1..];
        if (val_raw.len > 0 and val_raw[val_raw.len - 1] == '\n') val_raw = val_raw[0 .. val_raw.len - 1];

        // Avoid emitting duplicate JSON object keys if a parameter tag repeats (#62).
        var is_dup = false;
        for (seen_names.items) |prev| {
            if (std.mem.eql(u8, prev, p_name)) {
                is_dup = true;
                break;
            }
        }
        if (!is_dup) {
            try seen_names.append(gpa, p_name);
            if (!first) try args_json.append(gpa, ',');
            first = false;
            try appendJsonString(gpa, &args_json, p_name);
            try args_json.append(gpa, ':');
            if (tools != null) {
                switch (lookupParamSchemaType(tools, fn_name, p_name)) {
                    .non_string => try appendSmartJsonValue(gpa, &args_json, val_raw),
                    .string, .unknown => try appendJsonString(gpa, &args_json, val_raw),
                }
            } else {
                try appendSmartJsonValue(gpa, &args_json, val_raw);
            }
        }

        cursor = val_start[p_end + param_close.len ..];
    }
    try args_json.append(gpa, '}');

    const id_owned = try id_gen.resolve(gpa, null);
    errdefer gpa.free(id_owned);
    const name_owned = try gpa.dupe(u8, fn_name);
    errdefer gpa.free(name_owned);
    const args_owned = try args_json.toOwnedSlice(gpa);

    return .{ .id = id_owned, .name = name_owned, .arguments = args_owned };
}

fn parseJsonToolCall(gpa: Allocator, body: []const u8, id_gen: *tokenizer.ToolCallIdGen) Allocator.Error!?ToolCall {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;
    const name_val = obj.get("name") orelse return null;
    if (name_val != .string or name_val.string.len == 0) return null;

    // Guarantee `arguments` is a valid JSON object string per OpenAI spec (#62).
    const args_owned: []u8 = if (obj.get("arguments")) |av| switch (av) {
        .object => try std.json.Stringify.valueAlloc(gpa, av, .{}),
        .null => try gpa.dupe(u8, "{}"),
        .string => |s| blk: {
            const trimmed = std.mem.trim(u8, s, " \t\r\n");
            if (trimmed.len == 0) break :blk try gpa.dupe(u8, "{}");
            const inner = std.json.parseFromSlice(std.json.Value, gpa, trimmed, .{}) catch return null;
            defer inner.deinit();
            if (inner.value != .object) return null;
            break :blk try gpa.dupe(u8, trimmed);
        },
        else => return null,
    } else try gpa.dupe(u8, "{}");
    errdefer gpa.free(args_owned);

    const model_id: ?[]const u8 = if (obj.get("id")) |iv| (if (iv == .string and iv.string.len > 0) iv.string else null) else null;
    const id_owned = try id_gen.resolve(gpa, model_id);
    errdefer gpa.free(id_owned);
    const name_owned = try gpa.dupe(u8, name_val.string);

    return .{ .id = id_owned, .name = name_owned, .arguments = args_owned };
}

/// Writes `val` as a raw JSON literal if it is a valid JSON object/array/boolean/null/number,
/// otherwise JSON-escapes it as a string.
fn appendSmartJsonValue(gpa: Allocator, out: *std.ArrayList(u8), val: []const u8) Allocator.Error!void {
    const trimmed = std.mem.trim(u8, val, " \t\r\n");
    if (trimmed.len > 0 and (trimmed[0] == '{' or trimmed[0] == '[' or
        std.mem.eql(u8, trimmed, "true") or std.mem.eql(u8, trimmed, "false") or
        std.mem.eql(u8, trimmed, "null") or isJsonNumber(trimmed)))
    {
        if (std.json.parseFromSlice(std.json.Value, gpa, trimmed, .{})) |parsed| {
            defer parsed.deinit();
            try out.appendSlice(gpa, trimmed);
            return;
        } else |_| {
            // Fall through to emit as a quoted JSON string.
        }
    }
    try appendJsonString(gpa, out, val);
}

fn isJsonNumber(s: []const u8) bool {
    if (s.len == 0) return false;
    var i: usize = 0;
    if (s[i] == '-') i += 1;
    if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
    // Reject leading zeros like "0123" (keep those as strings, e.g. zip codes / octals).
    if (s[i] == '0' and i + 1 < s.len and s[i + 1] >= '0' and s[i + 1] <= '9') return false;
    return true;
}

fn appendJsonString(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0x08 => try out.appendSlice(gpa, "\\b"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    const esc = std.mem.print(&buf, "\\u{x:0>4}", .{c}) catch |err|
                        std.debug.panic("json unicode escape buffer overflow: {t}", .{err});
                    try out.appendSlice(gpa, esc);
                } else {
                    try out.append(gpa, c);
                }
            },
        }
    }
    try out.append(gpa, '"');
}

/// Incremental streaming parser that separates normal text content from
/// `<tool_call>...</tool_call>` blocks with zero extra buffering on plain text.
pub const StreamParser = struct {
    gpa: Allocator,
    enabled: bool,
    tools: ?[]const std.json.Value = null,
    in_tool: bool = false,
    buf: std.ArrayList(u8) = .empty,
    local_id_gen: tokenizer.ToolCallIdGen,
    external_id_gen: ?*tokenizer.ToolCallIdGen = null,
    call_count: u32 = 0,

    /// Initializes a streaming parser without tool schemas.
    pub fn init(gpa: Allocator, enabled: bool) StreamParser {
        return .{ .gpa = gpa, .enabled = enabled, .local_id_gen = tokenizer.ToolCallIdGen.init(0) };
    }

    /// Initializes a streaming parser with request `tools` schemas for schema-aware
    /// XML parameter typing (`#62`).
    pub fn initWithTools(gpa: Allocator, enabled: bool, tools: ?[]const std.json.Value) StreamParser {
        return .{
            .gpa = gpa,
            .enabled = enabled,
            .tools = tools,
            .local_id_gen = tokenizer.ToolCallIdGen.init(0),
        };
    }

    /// Initializes a streaming parser bound to a request-scoped `ToolCallIdGen`
    /// carrying earlier conversation IDs (`#195`).
    pub fn initWithToolsAndIdGen(
        gpa: Allocator,
        enabled: bool,
        tools: ?[]const std.json.Value,
        id_gen: ?*tokenizer.ToolCallIdGen,
    ) StreamParser {
        return .{
            .gpa = gpa,
            .enabled = enabled,
            .tools = tools,
            .local_id_gen = tokenizer.ToolCallIdGen.init(0),
            .external_id_gen = id_gen,
        };
    }

    /// Releases the internal streaming accumulation buffer and local ID state.
    pub fn deinit(self: *StreamParser) void {
        self.buf.deinit(self.gpa);
        self.local_id_gen.deinit(self.gpa);
    }

    /// Feeds a content delta. Invokes `onText(ctx, slice)` for normal content
    /// and `onCall(ctx, index, call)` for each completed tool call.
    pub fn feed(
        self: *StreamParser,
        delta: []const u8,
        ctx: anytype,
        comptime onText: fn (@TypeOf(ctx), []const u8) anyerror!void,
        comptime onCall: fn (@TypeOf(ctx), u32, *const ToolCall) anyerror!void,
    ) anyerror!void {
        if (!self.enabled) {
            if (delta.len > 0) try onText(ctx, delta);
            return;
        }
        if (delta.len == 0) return;
        try self.buf.appendSlice(self.gpa, delta);

        while (self.buf.items.len > 0) {
            if (!self.in_tool) {
                if (std.mem.find(u8, self.buf.items, open_tag)) |pos| {
                    if (pos > 0) try onText(ctx, self.buf.items[0..pos]);
                    const remain = self.buf.items.len - (pos + open_tag.len);
                    std.mem.copyForwards(u8, self.buf.items[0..remain], self.buf.items[pos + open_tag.len ..]);
                    self.buf.items.len = remain;
                    self.in_tool = true;
                } else {
                    const keep = partialSuffixLen(self.buf.items, open_tag);
                    const emit_len = self.buf.items.len - keep;
                    if (emit_len > 0) {
                        try onText(ctx, self.buf.items[0..emit_len]);
                        if (keep > 0) std.mem.copyForwards(u8, self.buf.items[0..keep], self.buf.items[emit_len..]);
                        self.buf.items.len = keep;
                    }
                    break;
                }
            } else {
                if (std.mem.find(u8, self.buf.items, close_tag)) |pos| {
                    const raw_body = self.buf.items[0..pos];
                    const id_gen = self.external_id_gen orelse &self.local_id_gen;
                    if (try parseToolCallBodyWithIdGen(self.gpa, raw_body, id_gen, self.tools)) |parsed| {
                        var tc = parsed;
                        defer tc.deinit(self.gpa);
                        const idx = self.call_count;
                        self.call_count += 1;
                        try onCall(ctx, idx, &tc);
                    } else {
                        // Never silently drop an unparsable `<tool_call>...</tool_call>` block (#62, #66):
                        // emit the original span as normal text so the caller sees it instead of a silent stop.
                        try onText(ctx, open_tag);
                        try onText(ctx, raw_body);
                        try onText(ctx, close_tag);
                    }
                    const remain = self.buf.items.len - (pos + close_tag.len);
                    std.mem.copyForwards(u8, self.buf.items[0..remain], self.buf.items[pos + close_tag.len ..]);
                    self.buf.items.len = remain;
                    self.in_tool = false;
                } else {
                    break;
                }
            }
        }
    }

    /// Flushes any trailing buffered bytes at end-of-stream. An unclosed `<tool_call>`
    /// block (missing `</tool_call>`, e.g. truncated by `max_tokens`) is always emitted
    /// as plain text rather than executed as a partial tool call (`#62`).
    pub fn finish(
        self: *StreamParser,
        ctx: anytype,
        comptime onText: fn (@TypeOf(ctx), []const u8) anyerror!void,
        comptime onCall: fn (@TypeOf(ctx), u32, *const ToolCall) anyerror!void,
    ) anyerror!void {
        _ = onCall;
        if (self.in_tool) {
            try onText(ctx, open_tag);
            if (self.buf.items.len > 0) try onText(ctx, self.buf.items);
        } else if (self.buf.items.len > 0) {
            try onText(ctx, self.buf.items);
        }
        self.buf.items.len = 0;
        self.in_tool = false;
    }
};

fn partialSuffixLen(haystack: []const u8, needle: []const u8) usize {
    const max_len = @min(haystack.len, needle.len - 1);
    var k: usize = max_len;
    while (k > 0) : (k -= 1) {
        if (std.mem.eql(u8, haystack[haystack.len - k ..], needle[0..k])) return k;
    }
    return 0;
}

test "parseXmlToolCall parses Qwen4 function and typed parameters" {
    const gpa = std.testing.allocator;
    const raw =
        \\
        \\<function=read>
        \\<parameter=path>
        \\src/serve/http.zig
        \\</parameter>
        \\<parameter=limit>
        \\50
        \\</parameter>
        \\<parameter=recursive>
        \\true
        \\</parameter>
        \\</function>
        \\
    ;
    var tc = (try parseToolCallBody(gpa, raw, 7)).?;
    defer tc.deinit(gpa);
    try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(tc.id));
    try std.testing.expectEqualStrings("read", tc.name);
    try std.testing.expectEqualStrings("{\"path\":\"src/serve/http.zig\",\"limit\":50,\"recursive\":true}", tc.arguments);
}

test "parseJsonToolCall parses JSON fallback format" {
    const gpa = std.testing.allocator;
    var tc = (try parseToolCallBody(gpa, "{\"name\":\"bash\",\"arguments\":{\"command\":\"ls -la\"}}", 1)).?;
    defer tc.deinit(gpa);
    try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(tc.id));
    try std.testing.expectEqualStrings("bash", tc.name);
    try std.testing.expectEqualStrings("{\"command\":\"ls -la\"}", tc.arguments);
}

test "StreamParser splits text and fragmented tool_call chunks cleanly" {
    const gpa = std.testing.allocator;
    const Sink = struct {
        text: std.ArrayList(u8) = .empty,
        calls: std.ArrayList(ToolCall) = .empty,
        gpa: Allocator,

        fn onText(self: *@This(), s: []const u8) anyerror!void {
            try self.text.appendSlice(self.gpa, s);
        }
        fn onCall(self: *@This(), _: u32, tc: *const ToolCall) anyerror!void {
            try self.calls.append(self.gpa, .{
                .id = try self.gpa.dupe(u8, tc.id),
                .name = try self.gpa.dupe(u8, tc.name),
                .arguments = try self.gpa.dupe(u8, tc.arguments),
            });
        }
    };
    var sink = Sink{ .gpa = gpa };
    defer {
        sink.text.deinit(gpa);
        for (sink.calls.items) |*c| c.deinit(gpa);
        sink.calls.deinit(gpa);
    }

    var p = StreamParser.init(gpa, true);
    defer p.deinit();
    const chunks = [_][]const u8{
        "Let me check ",
        "that.<tool_",
        "call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool",
        "_call>Done.",
    };
    for (chunks) |ch| try p.feed(ch, &sink, Sink.onText, Sink.onCall);
    try p.finish(&sink, Sink.onText, Sink.onCall);

    try std.testing.expectEqualStrings("Let me check that.Done.", sink.text.items);
    try std.testing.expectEqual(@as(usize, 1), sink.calls.items.len);
    try std.testing.expectEqualStrings("bash", sink.calls.items[0].name);
    try std.testing.expectEqualStrings("{\"command\":\"ls -la\"}", sink.calls.items[0].arguments);
}

test "StreamParser emits truncated and unparsable tool calls as text (#62, #66)" {
    const gpa = std.testing.allocator;
    const Sink = struct {
        text: std.ArrayList(u8) = .empty,
        calls: std.ArrayList(ToolCall) = .empty,
        gpa: Allocator,

        fn onText(self: *@This(), s: []const u8) anyerror!void {
            try self.text.appendSlice(self.gpa, s);
        }
        fn onCall(self: *@This(), _: u32, tc: *const ToolCall) anyerror!void {
            try self.calls.append(self.gpa, .{
                .id = try self.gpa.dupe(u8, tc.id),
                .name = try self.gpa.dupe(u8, tc.name),
                .arguments = try self.gpa.dupe(u8, tc.arguments),
            });
        }
    };

    // 1. Truncated call at end-of-stream (missing </parameter>, </function>, </tool_call>).
    {
        var sink = Sink{ .gpa = gpa };
        defer {
            sink.text.deinit(gpa);
            for (sink.calls.items) |*c| c.deinit(gpa);
            sink.calls.deinit(gpa);
        }
        var p = StreamParser.init(gpa, true);
        defer p.deinit();
        const truncated = "<tool_call>\n<function=bash>\n<parameter=command>\nrm -rf /home/user/bu";
        try p.feed(truncated, &sink, Sink.onText, Sink.onCall);
        try p.finish(&sink, Sink.onText, Sink.onCall);
        try std.testing.expectEqual(@as(usize, 0), sink.calls.items.len);
        try std.testing.expectEqualStrings(truncated, sink.text.items);
    }

    // 2. Unparsable body closed mid-stream MUST be emitted as text (never dropped).
    {
        var sink = Sink{ .gpa = gpa };
        defer {
            sink.text.deinit(gpa);
            for (sink.calls.items) |*c| c.deinit(gpa);
            sink.calls.deinit(gpa);
        }
        var p = StreamParser.init(gpa, true);
        defer p.deinit();
        const raw = "Hi <tool_call>bash ls</tool_call> bye";
        try p.feed(raw, &sink, Sink.onText, Sink.onCall);
        try p.finish(&sink, Sink.onText, Sink.onCall);
        try std.testing.expectEqual(@as(usize, 0), sink.calls.items.len);
        try std.testing.expectEqualStrings(raw, sink.text.items);
    }

    // 3. Two valid calls with text before, between, and after.
    {
        var sink = Sink{ .gpa = gpa };
        defer {
            sink.text.deinit(gpa);
            for (sink.calls.items) |*c| c.deinit(gpa);
            sink.calls.deinit(gpa);
        }
        var p = StreamParser.init(gpa, true);
        defer p.deinit();
        const raw = "A<tool_call>\n<function=f1>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>B" ++
            "<tool_call>{\"name\":\"f2\",\"arguments\":{\"y\":\"ok\"}}</tool_call>C";
        try p.feed(raw, &sink, Sink.onText, Sink.onCall);
        try p.finish(&sink, Sink.onText, Sink.onCall);
        try std.testing.expectEqualStrings("ABC", sink.text.items);
        try std.testing.expectEqual(@as(usize, 2), sink.calls.items.len);
        try std.testing.expectEqualStrings("f1", sink.calls.items[0].name);
        try std.testing.expectEqualStrings("f2", sink.calls.items[1].name);
        try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(sink.calls.items[0].id));
        try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(sink.calls.items[1].id));
        try std.testing.expect(!std.mem.eql(u8, sink.calls.items[0].id, sink.calls.items[1].id));
    }
}

test "StreamParser assigns unique 9-char IDs across answers and deduplicates model IDs (#195)" {
    const gpa = std.testing.allocator;
    const Sink = struct {
        calls: std.ArrayList(ToolCall) = .empty,
        gpa: Allocator,

        fn onText(_: *@This(), _: []const u8) anyerror!void {
            // Ignored during tool-call ID uniqueness test.
        }
        fn onCall(self: *@This(), _: u32, tc: *const ToolCall) anyerror!void {
            const id_dup = try self.gpa.dupe(u8, tc.id);
            errdefer self.gpa.free(id_dup);
            const name_dup = try self.gpa.dupe(u8, tc.name);
            errdefer self.gpa.free(name_dup);
            const args_dup = try self.gpa.dupe(u8, tc.arguments);
            errdefer self.gpa.free(args_dup);
            try self.calls.append(self.gpa, .{ .id = id_dup, .name = name_dup, .arguments = args_dup });
        }
    };

    // Two answers in a row (two fresh parsers) produce two distinct 9-char IDs.
    var s1: Sink = .{ .gpa = gpa };
    defer {
        for (s1.calls.items) |*c| c.deinit(gpa);
        s1.calls.deinit(gpa);
    }
    var p1 = StreamParser.init(gpa, true);
    defer p1.deinit();
    try p1.feed("<tool_call><function=ls></function></tool_call>", &s1, Sink.onText, Sink.onCall);
    try p1.finish(&s1, Sink.onText, Sink.onCall);

    var s2: Sink = .{ .gpa = gpa };
    defer {
        for (s2.calls.items) |*c| c.deinit(gpa);
        s2.calls.deinit(gpa);
    }
    var p2 = StreamParser.init(gpa, true);
    defer p2.deinit();
    try p2.feed("<tool_call><function=ls></function></tool_call>", &s2, Sink.onText, Sink.onCall);
    try p2.finish(&s2, Sink.onText, Sink.onCall);

    try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(s1.calls.items[0].id));
    try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(s2.calls.items[0].id));
    try std.testing.expect(!std.mem.eql(u8, s1.calls.items[0].id, s2.calls.items[0].id));

    // Model-emitted JSON ID is kept when unique and replaced when colliding with history.
    var req_gen = tokenizer.ToolCallIdGen.initSeeded(0x195_A1B2);
    defer req_gen.deinit(gpa);
    try req_gen.recordExisting(gpa, "prevId123");

    var s3: Sink = .{ .gpa = gpa };
    defer {
        for (s3.calls.items) |*c| c.deinit(gpa);
        s3.calls.deinit(gpa);
    }
    var p3 = StreamParser.initWithToolsAndIdGen(gpa, true, null, &req_gen);
    defer p3.deinit();
    const raw3 = "<tool_call>{\"id\":\"freshId01\",\"name\":\"f1\",\"arguments\":{}}</tool_call>" ++
        "<tool_call>{\"id\":\"prevId123\",\"name\":\"f2\",\"arguments\":{}}</tool_call>";
    try p3.feed(raw3, &s3, Sink.onText, Sink.onCall);
    try p3.finish(&s3, Sink.onText, Sink.onCall);

    try std.testing.expectEqual(@as(usize, 2), s3.calls.items.len);
    try std.testing.expectEqualStrings("freshId01", s3.calls.items[0].id);
    try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(s3.calls.items[1].id));
    try std.testing.expect(!std.mem.eql(u8, "prevId123", s3.calls.items[1].id));
}

test "parseToolCallBody enforces object arguments and schema-aware typing (#62)" {
    const gpa = std.testing.allocator;

    // Non-object JSON arguments are rejected.
    try std.testing.expect((try parseToolCallBody(gpa, "{\"name\":\"bash\",\"arguments\":\"hello\"}", 1)) == null);
    try std.testing.expect((try parseToolCallBody(gpa, "{\"name\":\"bash\",\"arguments\":[1,2]}", 1)) == null);
    try std.testing.expect((try parseToolCallBody(gpa, "{\"name\":\"bash\",\"arguments\":42}", 1)) == null);

    // String-encoded JSON object arguments are accepted.
    {
        var tc = (try parseToolCallBody(gpa, "{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"pwd\\\"}\"}", 1)).?;
        defer tc.deinit(gpa);
        try std.testing.expectEqualStrings("{\"command\":\"pwd\"}", tc.arguments);
    }

    // Missing </function> or </parameter> is rejected even if </tool_call> arrives.
    try std.testing.expect((try parseToolCallBody(gpa, "<function=bash><parameter=command>ls</parameter>", 1)) == null);
    try std.testing.expect((try parseToolCallBody(gpa, "<function=bash><parameter=command>ls</function>", 1)) == null);

    // Schema-aware XML typing keeps declared strings as strings even when numeric/boolean.
    const schema_json =
        \\[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"zip":{"type":"string"},"flag":{"type":"string"},"limit":{"type":"integer"},"strict":{"type":"boolean"}}}}}]
    ;
    const parsed_tools = try std.json.parseFromSlice([]const std.json.Value, gpa, schema_json, .{});
    defer parsed_tools.deinit();

    const xml =
        \\<function=lookup>
        \\<parameter=zip>
        \\12345
        \\</parameter>
        \\<parameter=flag>
        \\true
        \\</parameter>
        \\<parameter=limit>
        \\50
        \\</parameter>
        \\<parameter=strict>
        \\false
        \\</parameter>
        \\<parameter=zip>
        \\99999
        \\</parameter>
        \\</function>
    ;
    var tc = (try parseToolCallBodyWithTools(gpa, xml, 3, parsed_tools.value)).?;
    defer tc.deinit(gpa);
    try std.testing.expectEqualStrings(
        "{\"zip\":\"12345\",\"flag\":\"true\",\"limit\":50,\"strict\":false}",
        tc.arguments,
    );
}
