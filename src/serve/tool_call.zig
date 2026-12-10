//! OpenAI-compatible Tool Calling formatter and streaming parser for Qwen4
//! (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`)
//! with automatic JSON fallback (`<tool_call>{"name":...,"arguments":...}</tool_call>`).

const std = @import("std");
const Allocator = std.mem.Allocator;

/// A parsed function tool call ready for OpenAI `tool_calls` JSON serialization.
pub const ToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,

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
    var out: std.ArrayListUnmanaged(u8) = .empty;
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

/// Renders assistant history `tool_calls` into Qwen4's native `<tool_call>` XML
/// representation so multi-turn agent loops match training format exactly.
pub fn formatHistoryToolCalls(gpa: Allocator, calls: []const HistoryToolCall) Allocator.Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(gpa);

    for (calls) |call| {
        try out.appendSlice(gpa, "<tool_call>\n<function=");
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
        try out.appendSlice(gpa, "</function>\n</tool_call>");
    }
    return out.toOwnedSlice(gpa);
}

/// Parses the body inside `<tool_call> ... </tool_call>` (either Qwen4 XML
/// `<function=name><parameter=k>v</parameter></function>` or JSON
/// `{"name": "...", "arguments": {...}}`) into a `ToolCall`.
pub fn parseToolCallBody(gpa: Allocator, raw_body: []const u8, call_seq: u32) Allocator.Error!?ToolCall {
    const body = std.mem.trim(u8, raw_body, " \t\r\n");
    if (body.len == 0) return null;

    if (std.mem.find(u8, body, "<function=")) |fn_pos| {
        return parseXmlToolCall(gpa, body[fn_pos..], call_seq);
    }
    if (body[0] == '{') {
        return parseJsonToolCall(gpa, body, call_seq);
    }
    return null;
}

fn parseXmlToolCall(gpa: Allocator, s: []const u8, call_seq: u32) Allocator.Error!?ToolCall {
    const prefix = "<function=";
    if (!std.mem.startsWith(u8, s, prefix)) return null;
    const after_prefix = s[prefix.len..];
    const gt_idx = std.mem.findScalar(u8, after_prefix, '>') orelse return null;
    const fn_name = std.mem.trim(u8, after_prefix[0..gt_idx], " \t\r\n");
    if (fn_name.len == 0) return null;

    const rest_all = after_prefix[gt_idx + 1 ..];
    const end_fn = std.mem.find(u8, rest_all, "</function>") orelse rest_all.len;
    var cursor = rest_all[0..end_fn];

    var args_json: std.ArrayListUnmanaged(u8) = .empty;
    errdefer args_json.deinit(gpa);
    try args_json.append(gpa, '{');
    var first = true;

    const param_open = "<parameter=";
    const param_close = "</parameter>";
    while (std.mem.find(u8, cursor, param_open)) |p_pos| {
        const after_p = cursor[p_pos + param_open.len ..];
        const p_gt = std.mem.findScalar(u8, after_p, '>') orelse break;
        const p_name = std.mem.trim(u8, after_p[0..p_gt], " \t\r\n");
        const val_start = after_p[p_gt + 1 ..];
        const p_end = std.mem.find(u8, val_start, param_close) orelse val_start.len;
        var val_raw = val_start[0..p_end];
        // Strip at most one leading and one trailing newline added by the template.
        if (val_raw.len > 0 and val_raw[0] == '\n') val_raw = val_raw[1..];
        if (val_raw.len > 0 and val_raw[val_raw.len - 1] == '\n') val_raw = val_raw[0 .. val_raw.len - 1];

        if (!first) try args_json.append(gpa, ',');
        first = false;
        try appendJsonString(gpa, &args_json, p_name);
        try args_json.append(gpa, ':');
        try appendSmartJsonValue(gpa, &args_json, val_raw);

        cursor = if (p_end + param_close.len <= val_start.len)
            val_start[p_end + param_close.len ..]
        else
            "";
    }
    try args_json.append(gpa, '}');

    var id_buf: [32]u8 = undefined;
    const id_str = std.fmt.bufPrint(&id_buf, "call_{d}", .{call_seq}) catch unreachable;
    const id_owned = try gpa.dupe(u8, id_str);
    errdefer gpa.free(id_owned);
    const name_owned = try gpa.dupe(u8, fn_name);
    errdefer gpa.free(name_owned);
    const args_owned = try args_json.toOwnedSlice(gpa);

    return .{ .id = id_owned, .name = name_owned, .arguments = args_owned };
}

fn parseJsonToolCall(gpa: Allocator, body: []const u8, call_seq: u32) Allocator.Error!?ToolCall {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;
    const name_val = obj.get("name") orelse return null;
    if (name_val != .string or name_val.string.len == 0) return null;

    const args_owned = if (obj.get("arguments")) |av| switch (av) {
        .string => |s| try gpa.dupe(u8, s),
        else => try std.json.Stringify.valueAlloc(gpa, av, .{}),
    } else try gpa.dupe(u8, "{}");
    errdefer gpa.free(args_owned);

    var id_buf: [32]u8 = undefined;
    const id_str = std.fmt.bufPrint(&id_buf, "call_{d}", .{call_seq}) catch unreachable;
    const id_owned = try gpa.dupe(u8, id_str);
    errdefer gpa.free(id_owned);
    const name_owned = try gpa.dupe(u8, name_val.string);

    return .{ .id = id_owned, .name = name_owned, .arguments = args_owned };
}

/// Writes `val` as a raw JSON literal if it is a valid JSON object/array/boolean/null/number,
/// otherwise JSON-escapes it as a string.
fn appendSmartJsonValue(gpa: Allocator, out: *std.ArrayListUnmanaged(u8), val: []const u8) Allocator.Error!void {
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

fn appendJsonString(gpa: Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) Allocator.Error!void {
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
                    const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch unreachable;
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
    in_tool: bool = false,
    buf: std.ArrayListUnmanaged(u8) = .empty,
    next_id: u32 = 1,
    call_count: u32 = 0,

    pub fn init(gpa: Allocator, enabled: bool) StreamParser {
        return .{ .gpa = gpa, .enabled = enabled };
    }

    pub fn deinit(self: *StreamParser) void {
        self.buf.deinit(self.gpa);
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
                    if (try parseToolCallBody(self.gpa, raw_body, self.next_id)) |parsed| {
                        var tc = parsed;
                        defer tc.deinit(self.gpa);
                        const idx = self.call_count;
                        self.call_count += 1;
                        self.next_id += 1;
                        try onCall(ctx, idx, &tc);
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

    /// Flushes any trailing buffered bytes at end-of-stream.
    pub fn finish(
        self: *StreamParser,
        ctx: anytype,
        comptime onText: fn (@TypeOf(ctx), []const u8) anyerror!void,
        comptime onCall: fn (@TypeOf(ctx), u32, *const ToolCall) anyerror!void,
    ) anyerror!void {
        if (self.buf.items.len == 0) return;
        if (self.in_tool) {
            if (try parseToolCallBody(self.gpa, self.buf.items, self.next_id)) |parsed| {
                var tc = parsed;
                defer tc.deinit(self.gpa);
                const idx = self.call_count;
                self.call_count += 1;
                self.next_id += 1;
                try onCall(ctx, idx, &tc);
            } else {
                try onText(ctx, open_tag);
                try onText(ctx, self.buf.items);
            }
        } else {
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
    try std.testing.expectEqualStrings("call_7", tc.id);
    try std.testing.expectEqualStrings("read", tc.name);
    try std.testing.expectEqualStrings("{\"path\":\"src/serve/http.zig\",\"limit\":50,\"recursive\":true}", tc.arguments);
}

test "parseJsonToolCall parses JSON fallback format" {
    const gpa = std.testing.allocator;
    var tc = (try parseToolCallBody(gpa, "{\"name\":\"bash\",\"arguments\":{\"command\":\"ls -la\"}}", 1)).?;
    defer tc.deinit(gpa);
    try std.testing.expectEqualStrings("call_1", tc.id);
    try std.testing.expectEqualStrings("bash", tc.name);
    try std.testing.expectEqualStrings("{\"command\":\"ls -la\"}", tc.arguments);
}

test "StreamParser splits text and fragmented tool_call chunks cleanly" {
    const gpa = std.testing.allocator;
    const Sink = struct {
        text: std.ArrayListUnmanaged(u8) = .empty,
        calls: std.ArrayListUnmanaged(ToolCall) = .empty,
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
