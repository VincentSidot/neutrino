//! ATEM chat/reasoning/tool-calling prompt formatter and streaming channel
//! parser for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! Matches `meta-models/Muse-Glimmer-1.5-30B/chat_template.jinja`:
//! - Multi-recipient protocol (`<|start|>`, `<|message|>`, `<|eom|>`, `<|eot|>`,
//!   `to=self` private reasoning, `to=commentary`, `to=<tool_name>` `<atem:function_calls>`,
//!   `to=user` final answer) with anti-injection escaping (`<|` -> `< |`).
//! - Re-exports `GlimmerTokenizer`, `SpecialIds`, and `nextGlimmerChunk` from `bpe.zig`.

const std = @import("std");
const tokenizer = @import("tokenizer");
const bpe = @import("bpe.zig");

const Allocator = std.mem.Allocator;

/// Canonical Muse-Glimmer-1.5 special token IDs (`200,000..202,047`).
pub const SpecialIds = bpe.SpecialIds;
/// Byte-level BPE tokenizer for Muse-Glimmer-1.5-30B.
pub const GlimmerTokenizer = bpe.GlimmerTokenizer;
/// Exact `o200k` / Llama-4 pre-tokenizer chunker.
pub const nextGlimmerChunk = bpe.nextGlimmerChunk;

/// Errors returned by Muse-Glimmer chat formatting and tokenization helpers.
pub const Error = error{
    InvalidRole,
    MissingToolName,
    InvalidToolArguments,
} || bpe.Error;

/// Reasoning effort level mapped to Muse-Glimmer's `Reasoning strength: N.` prompt control.
pub const ReasoningEffort = enum {
    /// Disables private reasoning by prefilling ` to=user<|message|>` after `<|start|>assistant`.
    off,
    /// `Reasoning strength: 8.`
    low,
    /// `Reasoning strength: 32.`
    medium,
    /// `Reasoning strength: 256.`
    high,
    /// `Reasoning strength: 512.`
    xhigh,

    /// Numeric strength inserted into the system prompt (`chat_template.jinja`).
    pub fn strength(self: ReasoningEffort) u32 {
        return switch (self) {
            .off, .low => 8,
            .medium => 32,
            .high => 256,
            .xhigh => 512,
        };
    }

    /// Converts neutrino's shared `tokenizer.ReasoningEffort` into Muse-Glimmer's scale.
    pub fn fromTokenizer(e: tokenizer.ReasoningEffort) ReasoningEffort {
        return switch (e) {
            .off => .off,
            .low => .low,
            .high => .high,
            .xhigh => .xhigh,
        };
    }

    /// Parses an OpenAI / Muse-Glimmer `reasoning_effort` string.
    pub fn parse(s: []const u8) ?ReasoningEffort {
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) return .off;
        if (std.mem.eql(u8, s, "low")) return .low;
        if (std.mem.eql(u8, s, "medium")) return .medium;
        if (std.mem.eql(u8, s, "high")) return .high;
        if (std.mem.eql(u8, s, "xhigh") or std.mem.eql(u8, s, "max")) return .xhigh;
        return null;
    }
};

/// One assistant tool-call history entry formatted into an ATEM `<atem:function_calls>` block.
pub const ToolCallInput = struct {
    id: ?[]const u8 = null,
    name: []const u8,
    /// Raw JSON string representing function arguments.
    arguments_json: []const u8 = "{}",
};

/// One chat message handed to `formatChat` / `encodeChat`.
pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8 = "",
    reasoning_content: []const u8 = "",
    tool_calls: []const ToolCallInput = &.{},
    tool_call_id: ?[]const u8 = null,
    name: ?[]const u8 = null,
    /// Optional explicit assistant recipient (`"user"`, `"self"`, `"commentary"`, or tool name).
    recipient: ?[]const u8 = null,
    /// Optional structured multimodal content parts (emits `<|patch|>` for `.image`, `#154`).
    parts: ?[]const tokenizer.ContentPart = null,
};

/// Options controlling `formatChat` / `encodeChat`.
pub const FormatOptions = struct {
    reasoning_effort: ReasoningEffort = .high,
    add_generation_prompt: bool = true,
    cutoff_date: []const u8 = "2026-02-28",
    current_date: ?[]const u8 = null,
    /// Optional raw OpenAI `tools` JSON array (`function` and/or `namespace` entries).
    tools: ?[]const std.json.Value = null,
    /// Optional raw JSON schema string for `response_format: { type: "json_schema" }`.
    response_json_schema: ?[]const u8 = null,
};

/// One parsed ATEM tool invocation emitted by `AtemStreamParser`.
pub const ParsedToolCall = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const u8,
};

// ============================================================================
// ATEM Chat Prompt Formatter (Exact `chat_template.jinja` Parity)
// ============================================================================

/// Appends anti-injection escaped text (`<|` -> `< |`, `<image>` -> `< image>`, `<video>` -> `< video>`).
pub fn appendEsc(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var i: usize = 0;
    while (i < s.len) {
        if (std.mem.startsWith(u8, s[i..], "<|")) {
            try out.appendSlice(gpa, "< |");
            i += 2;
        } else if (std.mem.startsWith(u8, s[i..], "<image>")) {
            try out.appendSlice(gpa, "< image>");
            i += 7;
        } else if (std.mem.startsWith(u8, s[i..], "<video>")) {
            try out.appendSlice(gpa, "< video>");
            i += 7;
        } else {
            try out.append(gpa, s[i]);
            i += 1;
        }
    }
}

fn appendEscHeader(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(gpa);
    try appendEsc(gpa, &tmp, s);
    for (tmp.items) |b| try out.append(gpa, if (b == '\r' or b == '\n') ' ' else b);
}

fn appendEscAttr(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(gpa);
    try appendEscHeader(gpa, &tmp, s);
    for (tmp.items) |b| switch (b) {
        '&' => try out.appendSlice(gpa, "&amp;"),
        '"' => try out.appendSlice(gpa, "&quot;"),
        '\'' => try out.appendSlice(gpa, "&#39;"),
        '<' => try out.appendSlice(gpa, "&lt;"),
        '>' => try out.appendSlice(gpa, "&gt;"),
        else => try out.append(gpa, b),
    };
}

fn appendJsonEscapedString(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.append(gpa, '"');
    for (s) |c| switch (c) {
        '"' => try out.appendSlice(gpa, "\\\""),
        '\\' => try out.appendSlice(gpa, "\\\\"),
        '\n' => try out.appendSlice(gpa, "\\n"),
        '\r' => try out.appendSlice(gpa, "\\r"),
        '\t' => try out.appendSlice(gpa, "\\t"),
        0x08 => try out.appendSlice(gpa, "\\b"),
        0x0C => try out.appendSlice(gpa, "\\f"),
        else => if (c < 0x20) {
            var ubuf: [6]u8 = undefined;
            const hex = std.mem.print(&ubuf, "\\u{x:0>4}", .{c}) catch "\\u0000";
            try out.appendSlice(gpa, hex);
        } else {
            try out.append(gpa, c);
        },
    };
    try out.append(gpa, '"');
}

fn stringifyJsonValue(gpa: Allocator, out: *std.ArrayList(u8), val: std.json.Value) Allocator.Error!void {
    switch (val) {
        .null => try out.appendSlice(gpa, "null"),
        .bool => |b| try out.appendSlice(gpa, if (b) "true" else "false"),
        .integer => |n| {
            var buf: [32]u8 = undefined;
            try out.appendSlice(gpa, std.mem.print(&buf, "{d}", .{n}) catch "0");
        },
        .float => |f| {
            var buf: [64]u8 = undefined;
            try out.appendSlice(gpa, std.mem.print(&buf, "{d}", .{f}) catch "0");
        },
        .number_string => |ns| try out.appendSlice(gpa, ns),
        .string => |s| try appendJsonEscapedString(gpa, out, s),
        .array => |arr| {
            try out.append(gpa, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.appendSlice(gpa, ", ");
                try stringifyJsonValue(gpa, out, item);
            }
            try out.append(gpa, ']');
        },
        .object => |obj| {
            try out.append(gpa, '{');
            var it = obj.iterator();
            var idx: usize = 0;
            while (it.next()) |e| {
                if (idx > 0) try out.appendSlice(gpa, ", ");
                try appendJsonEscapedString(gpa, out, e.key_ptr.*);
                try out.appendSlice(gpa, ": ");
                try stringifyJsonValue(gpa, out, e.value_ptr.*);
                idx += 1;
            }
            try out.append(gpa, '}');
        },
    }
}

fn appendEscJsonValue(gpa: Allocator, out: *std.ArrayList(u8), val: std.json.Value) Allocator.Error!void {
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(gpa);
    try stringifyJsonValue(gpa, &tmp, val);
    try appendEsc(gpa, out, tmp.items);
}

fn appendEscJsonString(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(gpa);
    try appendJsonEscapedString(gpa, &tmp, s);
    try appendEsc(gpa, out, tmp.items);
}

fn replaceReasoningEffortPhrases(gpa: Allocator, s: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const pairs = [_]struct { from: []const u8, to: []const u8 }{
        .{ .from = "Reasoning effort", .to = "Reasoning strength" },
        .{ .from = "Reasoning Effort", .to = "Reasoning Strength" },
        .{ .from = "reasoning effort", .to = "reasoning strength" },
        .{ .from = "REASONING EFFORT", .to = "REASONING STRENGTH" },
    };
    var i: usize = 0;
    while (i < s.len) {
        var matched = false;
        for (pairs) |p| {
            if (std.mem.startsWith(u8, s[i..], p.from)) {
                try out.appendSlice(gpa, p.to);
                i += p.from.len;
                matched = true;
                break;
            }
        }
        if (!matched) {
            try out.append(gpa, s[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(gpa);
}

fn containsLowerAscii(haystack: []const u8, needle_lower: []const u8) bool {
    if (needle_lower.len == 0 or haystack.len < needle_lower.len) return false;
    var i: usize = 0;
    while (i + needle_lower.len <= haystack.len) : (i += 1) {
        var ok = true;
        for (needle_lower, 0..) |nc, j| {
            if (std.ascii.toLower(haystack[i + j]) != nc) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

fn appendFnLine(gpa: Allocator, out: *std.ArrayList(u8), name: []const u8, fn_obj: std.json.ObjectMap, deferred: bool) Allocator.Error!void {
    const desc: []const u8 = if (fn_obj.get("description")) |dv| (if (dv == .string) dv.string else "") else "";
    if (deferred) {
        var d_buf: std.ArrayList(u8) = .empty;
        defer d_buf.deinit(gpa);
        if (desc.len > 0) {
            try d_buf.appendSlice(gpa, desc);
            try d_buf.append(gpa, ' ');
        }
        try d_buf.appendSlice(gpa, "[deferred: use tool_search to load full schema]");
        try out.appendSlice(gpa, "\n{\"name\": ");
        try appendEscJsonString(gpa, out, name);
        try out.appendSlice(gpa, ", \"description\": ");
        try appendEscJsonString(gpa, out, d_buf.items);
        try out.appendSlice(gpa, ", \"defer_loading\": true}");
        return;
    }

    try out.appendSlice(gpa, "\n{\"name\": ");
    try appendEscJsonString(gpa, out, name);
    try out.appendSlice(gpa, ", \"description\": ");
    try appendEscJsonString(gpa, out, desc);
    try out.appendSlice(gpa, ", \"parameters\": ");

    if (fn_obj.get("parameters")) |pv| {
        if (pv == .object) {
            if (pv.object.count() == 0) {
                try out.appendSlice(gpa, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
            } else if (pv.object.get("additionalProperties") == null) {
                var ptmp: std.ArrayList(u8) = .empty;
                defer ptmp.deinit(gpa);
                try stringifyJsonValue(gpa, &ptmp, pv);
                if (ptmp.items.len > 0 and ptmp.items[ptmp.items.len - 1] == '}') {
                    ptmp.items.len -= 1;
                    try ptmp.appendSlice(gpa, ", \"additionalProperties\": false}");
                }
                try appendEsc(gpa, out, ptmp.items);
            } else {
                try appendEscJsonValue(gpa, out, pv);
            }
        } else {
            try appendEscJsonValue(gpa, out, pv);
        }
    } else {
        try out.appendSlice(gpa, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
    }
    try out.append(gpa, '}');
}

fn appendToolDefs(gpa: Allocator, out: *std.ArrayList(u8), tools: []const std.json.Value) Allocator.Error!void {
    try out.appendSlice(gpa,
        \\In this environment you have access to a set of tools you can use to answer the user's question.
        \\
        \\You can invoke a function by writing a "<atem:function_calls>" block like the following:
        \\<atem:function_calls>
        \\<atem:invoke name="$FUNCTION_NAME">
        \\<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
        \\...
        \\</atem:invoke>
        \\</atem:function_calls>
        \\
        \\String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
        \\Here are the functions available in JSONSchema format:
        \\
    );

    var meta: std.ArrayList(u8) = .empty;
    defer meta.deinit(gpa);
    var fns: std.ArrayList(u8) = .empty;
    defer fns.deinit(gpa);
    var loose_added = false;

    for (tools) |tool| {
        if (tool != .object) continue;
        const obj = tool.object;
        const is_ns = if (obj.get("type")) |tv| (tv == .string and std.mem.eql(u8, tv.string, "namespace")) else false;
        if (is_ns) {
            const ns_name: []const u8 = if (obj.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
            const ns_deferred = if (obj.get("defer_loading")) |dv| (dv == .bool and dv.bool) else false;
            const raw_desc: []const u8 = if (obj.get("description")) |dv| (if (dv == .string) dv.string else "") else "";
            var ns_desc: std.ArrayList(u8) = .empty;
            defer ns_desc.deinit(gpa);
            if (ns_deferred) {
                if (raw_desc.len > 0) {
                    try ns_desc.appendSlice(gpa, raw_desc);
                    try ns_desc.append(gpa, ' ');
                }
                try ns_desc.appendSlice(gpa, "[deferred: use tool_search to discover functions]");
            } else {
                try ns_desc.appendSlice(gpa, raw_desc);
            }
            try meta.appendSlice(gpa, "\n{\"name\": ");
            try appendEscJsonString(gpa, &meta, ns_name);
            try meta.appendSlice(gpa, ", \"description\": ");
            try appendEscJsonString(gpa, &meta, ns_desc.items);
            try meta.appendSlice(gpa, if (ns_deferred) ", \"has_deferred_functions\": true}" else "}");

            if (obj.get("tools")) |mv| {
                if (mv == .array) {
                    var flag_t = false;
                    var flag_f = false;
                    for (mv.array.items) |m| {
                        if (m != .object) continue;
                        const mfn = if (m.object.get("function")) |fv| (if (fv == .object) fv.object else m.object) else m.object;
                        const explicit_false = if (mfn.get("defer_loading")) |dv| (dv == .bool and !dv.bool) else false;
                        if (explicit_false) flag_f = true else flag_t = true;
                    }
                    for (mv.array.items) |m| {
                        if (m != .object) continue;
                        const mfn = if (m.object.get("function")) |fv| (if (fv == .object) fv.object else m.object) else m.object;
                        const m_name: []const u8 = if (mfn.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                        const explicit_false = if (mfn.get("defer_loading")) |dv| (dv == .bool and !dv.bool) else false;
                        const explicit_true = if (mfn.get("defer_loading")) |dv| (dv == .bool and dv.bool) else false;
                        const eager = flag_t and flag_f and explicit_false;
                        if (!ns_deferred or eager) {
                            const full_name = try gpa.print("{s}.{s}", .{ ns_name, m_name });
                            defer gpa.free(full_name);
                            try appendFnLine(gpa, &fns, full_name, mfn, if (ns_deferred) !eager else explicit_true);
                        }
                    }
                }
            }
        } else {
            const fn_obj = if (obj.get("function")) |fv| (if (fv == .object) fv.object else obj) else obj;
            const fn_name: []const u8 = if (fn_obj.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
            if (!loose_added) {
                try meta.appendSlice(gpa, "\n{\"name\": \"\", \"description\": \"\"}");
                loose_added = true;
            }
            const deferred = if (fn_obj.get("defer_loading")) |dv| (dv == .bool and dv.bool) else false;
            try appendFnLine(gpa, &fns, fn_name, fn_obj, deferred);
        }
    }

    try out.appendSlice(gpa, "// Tool metadata");
    try out.appendSlice(gpa, meta.items);
    try out.appendSlice(gpa, "\n// Function schemas");
    try out.appendSlice(gpa, fns.items);
    try out.appendSlice(gpa,
        \\
        \\
        \\Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
        \\(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)
        \\
        \\to=example_tool_name_1.example_function_name_1
        \\
        \\<atem:function_calls>
        \\<atem:invoke name="example_tool_name_1.example_function_name_1">
        \\<atem:parameter name="example_parameter_1">value_1</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
        \\
        \\to=example_tool_name_2.example_function_name_2
        \\
        \\<atem:function_calls>
        \\<atem:invoke name="example_tool_name_2.example_function_name_2">
        \\<atem:parameter name="example_parameter_2">This is the value for the second parameter
        \\that can span
        \\"multiple" lines
        \\</atem:parameter>
        \\<atem:parameter name="example_parameter_3">value_3</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
        \\
        \\Tool Use Constraints:
        \\You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.
    );
}

fn appendValidRecipients(gpa: Allocator, out: *std.ArrayList(u8), tools: ?[]const std.json.Value) Allocator.Error!void {
    try out.appendSlice(gpa,
        \\Use the appropriate recipient for each message:
        \\
        \\- "self": private reasoning and tool planning.
        \\- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
        \\
    );

    var tool_names: std.ArrayList([]u8) = .empty;
    defer {
        for (tool_names.items) |s| gpa.free(s);
        tool_names.deinit(gpa);
    }

    if (tools) |ts| {
        if (ts.len > 0) {
            var first_loose: ?[]const u8 = null;
            for (ts) |tool| {
                if (tool != .object) continue;
                const obj = tool.object;
                const is_ns = if (obj.get("type")) |tv| (tv == .string and std.mem.eql(u8, tv.string, "namespace")) else false;
                if (is_ns) {
                    const ns_name: []const u8 = if (obj.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                    try tool_names.append(gpa, try gpa.print("{s}.*", .{ns_name}));
                } else if (first_loose == null) {
                    const fn_obj = if (obj.get("function")) |fv| (if (fv == .object) fv.object else obj) else obj;
                    const fn_name: []const u8 = if (fn_obj.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                    first_loose = fn_name;
                    try tool_names.append(gpa, try gpa.print("[func_name] (e.g., {s})", .{fn_name}));
                }
            }
            std.sort.heap([]u8, tool_names.items, {}, struct {
                fn lessThan(_: void, a: []u8, b: []u8) bool {
                    return std.mem.order(u8, a, b) == .lt;
                }
            }.lessThan);
            try out.appendSlice(gpa, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
    }

    try out.appendSlice(gpa,
        \\- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.
        \\
        \\# Valid recipients: "self", "commentary"
    );

    var prev_name: ?[]const u8 = null;
    for (tool_names.items) |tn| {
        if (prev_name) |pn| {
            if (std.mem.eql(u8, pn, tn)) continue;
        }
        prev_name = tn;
        try out.appendSlice(gpa, ", \"");
        try appendEscHeader(gpa, out, tn);
        try out.append(gpa, '"');
    }
    try out.appendSlice(gpa, ", \"user\".");
}

fn appendAtemCall(gpa: Allocator, out: *std.ArrayList(u8), tc: ToolCallInput) Error!void {
    try out.appendSlice(gpa, "<atem:function_calls>\n<atem:invoke name=\"");
    try appendEscAttr(gpa, out, tc.name);
    try out.appendSlice(gpa, "\">\n");

    const trimmed = std.mem.trim(u8, tc.arguments_json, " \t\r\n");
    if (trimmed.len > 0) {
        var parsed = std.json.parseFromSlice(std.json.Value, gpa, trimmed, .{}) catch return error.InvalidToolArguments;
        defer parsed.deinit();
        if (parsed.value == .object) {
            var it = parsed.value.object.iterator();
            while (it.next()) |e| {
                try out.appendSlice(gpa, "<atem:parameter name=\"");
                try appendEscAttr(gpa, out, e.key_ptr.*);
                try out.appendSlice(gpa, "\">");
                switch (e.value_ptr.*) {
                    .bool => |b| try out.appendSlice(gpa, if (b) "true" else "false"),
                    .null => try out.appendSlice(gpa, "null"),
                    .string => |s| try appendEsc(gpa, out, s),
                    .integer => |n| {
                        var nbuf: [32]u8 = undefined;
                        try out.appendSlice(gpa, std.mem.print(&nbuf, "{d}", .{n}) catch "0");
                    },
                    .float => |f| {
                        var fbuf: [64]u8 = undefined;
                        try out.appendSlice(gpa, std.mem.print(&fbuf, "{d}", .{f}) catch "0");
                    },
                    .number_string => |ns| try appendEsc(gpa, out, ns),
                    .array, .object => try appendEscJsonValue(gpa, out, e.value_ptr.*),
                }
                try out.appendSlice(gpa, "</atem:parameter>\n");
            }
        }
    }
    try out.appendSlice(gpa, "</atem:invoke>\n</atem:function_calls>");
}

fn resolveToolName(messages: []const ChatMessage, msg: ChatMessage) ?[]const u8 {
    if (msg.name) |n| {
        if (n.len > 0) return n;
    }
    const tcid = msg.tool_call_id orelse return null;
    if (tcid.len == 0) return null;
    for (messages) |m| {
        for (m.tool_calls) |tc| {
            if (tc.id) |id| {
                if (std.mem.eql(u8, id, tcid)) return tc.name;
            }
        }
    }
    return tcid;
}

fn appendContent(gpa: Allocator, out: *std.ArrayList(u8), msg: ChatMessage) Allocator.Error!void {
    if (msg.parts) |parts| {
        for (parts) |part| switch (part) {
            .image => try out.appendSlice(gpa, "<|patch|>"),
            .text => |t| try appendEsc(gpa, out, t),
        };
    } else {
        try appendEsc(gpa, out, msg.content);
    }
}

/// Renders `messages` into the exact Muse-Glimmer-1.5 ATEM chat prompt text
/// (without leading `<|begin_of_text|>`, which `encodeChat` prepends as token `200000`).
pub fn formatChat(gpa: Allocator, messages: []const ChatMessage, opts: FormatOptions) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var instructions_buf: ?[]u8 = null;
    defer if (instructions_buf) |ib| gpa.free(ib);

    var rest: []const ChatMessage = messages;
    if (messages.len > 0 and (std.mem.eql(u8, messages[0].role, "system") or std.mem.eql(u8, messages[0].role, "developer"))) {
        var esc_tmp: std.ArrayList(u8) = .empty;
        defer esc_tmp.deinit(gpa);
        try appendEsc(gpa, &esc_tmp, messages[0].content);
        if (esc_tmp.items.len > 0) instructions_buf = try replaceReasoningEffortPhrases(gpa, esc_tmp.items);
        rest = messages[1..];
    }

    try out.appendSlice(gpa, "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: ");
    try out.appendSlice(gpa, opts.cutoff_date);
    try out.append(gpa, '.');

    if (opts.current_date) |cd| {
        if (cd.len > 0) {
            try out.appendSlice(gpa, "\n\nCurrent date: ");
            try out.appendSlice(gpa, cd);
            try out.append(gpa, '.');
        }
    }
    if (instructions_buf) |ib| {
        try out.appendSlice(gpa, "\n\n");
        try out.appendSlice(gpa, ib);
    }
    if (opts.tools) |ts| {
        if (ts.len > 0) {
            try out.appendSlice(gpa, "\n\n");
            try appendToolDefs(gpa, &out, ts);
        }
    }
    if (opts.response_json_schema) |schema| {
        if (schema.len > 0) {
            try out.appendSlice(gpa, "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
            try appendEsc(gpa, &out, schema);
        }
    }

    const instr_slice = instructions_buf orelse "";
    if (!containsLowerAscii(instr_slice, "reasoning strength:")) {
        var sbuf: [48]u8 = undefined;
        try out.appendSlice(gpa, std.mem.print(&sbuf, "\n\nReasoning strength: {d}.", .{opts.reasoning_effort.strength()}) catch "\n\nReasoning strength: 256.");
    }
    try out.appendSlice(gpa, "\n\n");
    try appendValidRecipients(gpa, &out, opts.tools);
    try out.appendSlice(gpa, "<|eot|>");

    for (rest, 0..) |msg, idx| {
        const role = msg.role;
        const next_same_role = (idx + 1 < rest.len) and std.mem.eql(u8, rest[idx + 1].role, role);
        const end_tok = if (next_same_role) "<|eom|>" else "<|eot|>";

        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            try out.appendSlice(gpa, "<|start|>");
            try out.appendSlice(gpa, role);
            try out.appendSlice(gpa, "<|message|>");
            try appendContent(gpa, &out, msg);
            try out.appendSlice(gpa, "<|eot|>");
        } else if (std.mem.eql(u8, role, "user")) {
            try out.appendSlice(gpa, "<|start|>user<|message|>");
            try appendContent(gpa, &out, msg);
            try out.appendSlice(gpa, "<|eot|>");
        } else if (std.mem.eql(u8, role, "tool")) {
            const tname = resolveToolName(messages, msg) orelse return error.MissingToolName;
            try out.appendSlice(gpa, "<|start|>tool ");
            try appendEscHeader(gpa, &out, tname);
            try out.appendSlice(gpa, "<|message|><tool_output name=\"");
            try appendEscAttr(gpa, &out, tname);
            try out.appendSlice(gpa, "\">\n");
            try appendContent(gpa, &out, msg);
            try out.appendSlice(gpa, "\n</tool_output><|eot|>");
        } else if (std.mem.eql(u8, role, "assistant")) {
            if (msg.reasoning_content.len > 0) {
                try out.appendSlice(gpa, "<|start|>assistant to=self<|message|>");
                try appendEsc(gpa, &out, msg.reasoning_content);
                try out.appendSlice(gpa, "<|eom|>");
            }
            const has_body = msg.content.len > 0 or (msg.parts != null and msg.parts.?.len > 0);
            if (msg.tool_calls.len > 0) {
                if (has_body) {
                    try out.appendSlice(gpa, "<|start|>assistant to=commentary<|message|>");
                    try appendContent(gpa, &out, msg);
                    try out.appendSlice(gpa, "<|eom|>");
                }
                for (msg.tool_calls, 0..) |tc, ti| {
                    try out.appendSlice(gpa, "<|start|>assistant to=");
                    try appendEscHeader(gpa, &out, tc.name);
                    try out.appendSlice(gpa, "<|message|>");
                    try appendAtemCall(gpa, &out, tc);
                    try out.appendSlice(gpa, if (ti + 1 == msg.tool_calls.len) end_tok else "<|eom|>");
                }
            } else if (has_body or msg.reasoning_content.len == 0) {
                const recip = msg.recipient orelse "user";
                const end_turn = std.mem.eql(u8, recip, "user");
                try out.appendSlice(gpa, "<|start|>assistant to=");
                try appendEscHeader(gpa, &out, recip);
                try out.appendSlice(gpa, "<|message|>");
                try appendContent(gpa, &out, msg);
                try out.appendSlice(gpa, if (end_turn) "<|eot|>" else "<|eom|>");
            }
        } else {
            return error.InvalidRole;
        }
    }

    if (opts.add_generation_prompt) {
        try out.appendSlice(gpa, "<|start|>assistant");
        if (opts.reasoning_effort == .off) try out.appendSlice(gpa, " to=user<|message|>");
    }
    return out.toOwnedSlice(gpa);
}

/// Formats `messages` with the Muse-Glimmer ATEM chat template and tokenizes into IDs
/// with a leading `<|begin_of_text|>` BOS token.
pub fn encodeChat(tok: *const GlimmerTokenizer, gpa: Allocator, messages: []const ChatMessage, opts: FormatOptions) Error![]u32 {
    const formatted = try formatChat(gpa, messages, opts);
    defer gpa.free(formatted);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    try out.append(gpa, tok.special.bos);
    try tok.encodeInto(gpa, formatted, true, &out);
    return out.toOwnedSlice(gpa);
}

/// Returns the token length of the leading fixed ATEM system/developer prefix
/// (`[<|begin_of_text|>] (<|start|>(system|developer)<|message|>...<|eot|>)+`)
/// right before the first conversation turn, or `0` if none is present (`0` heap allocs, `#196`).
pub fn findAtemSharedPrefixLen(tok: *const GlimmerTokenizer, prompt_ids: []const u32) usize {
    var pos: usize = 0;
    if (pos < prompt_ids.len and prompt_ids[pos] == tok.special.bos) {
        pos += 1;
    }

    var saw_rules = false;
    while (pos < prompt_ids.len and prompt_ids[pos] == tok.special.start) {
        const msg_idx = std.mem.findScalarPos(u32, prompt_ids, pos + 1, tok.special.message) orelse break;
        var role_buf: [16]u8 = undefined;
        var role_len: usize = 0;
        var invalid_role = false;
        for (prompt_ids[pos + 1 .. msg_idx]) |tid| {
            if (tok.isSpecial(tid)) {
                invalid_role = true;
                break;
            }
            const piece = tok.tokenBytes(tid);
            if (role_len + piece.len > role_buf.len) {
                invalid_role = true;
                break;
            }
            @memcpy(role_buf[role_len .. role_len + piece.len], piece);
            role_len += piece.len;
        }
        if (invalid_role) break;
        const role = role_buf[0..role_len];
        if (!std.mem.eql(u8, role, "system") and !std.mem.eql(u8, role, "developer")) break;

        const eot_idx = std.mem.findScalarPos(u32, prompt_ids, msg_idx + 1, tok.special.eot) orelse break;
        pos = eot_idx + 1;
        saw_rules = true;
    }
    return if (saw_rules) pos else 0;
}

// ============================================================================
// Streaming ATEM Channel & Tool-Call Parser
// ============================================================================

/// Active channel inside `AtemStreamParser`.
pub const StreamChannel = enum { header, reasoning, content, tool_call, finished };

/// Streaming token-to-channel parser splitting Muse-Glimmer ATEM assistant turns into
/// `.reasoning` (`to=self`), `.content` (`to=user`/`to=commentary`), and `ParsedToolCall` (`to=<tool>`).
pub const AtemStreamParser = struct {
    gpa: Allocator,
    channel: StreamChannel,
    header_buf: std.ArrayList(u8) = .empty,
    tool_name: std.ArrayList(u8) = .empty,
    tool_body: std.ArrayList(u8) = .empty,
    utf8_dec: tokenizer.StreamDecoder = .{},
    utf8_tmp: std.ArrayList(u8) = .empty,
    id_gen: tokenizer.ToolCallIdGen,
    tool_call_index: u32 = 0,

    /// Creates a streaming ATEM parser (`initial_user_channel = true` when prompt prefilled ` to=user<|message|>`).
    pub fn init(gpa: Allocator, initial_user_channel: bool) AtemStreamParser {
        return .{
            .gpa = gpa,
            .channel = if (initial_user_channel) .content else .header,
            .id_gen = tokenizer.ToolCallIdGen.init(0),
        };
    }

    /// Releases all internal scratch buffers.
    pub fn deinit(self: *AtemStreamParser) void {
        self.header_buf.deinit(self.gpa);
        self.tool_name.deinit(self.gpa);
        self.tool_body.deinit(self.gpa);
        self.utf8_tmp.deinit(self.gpa);
        self.id_gen.deinit(self.gpa);
        self.* = undefined;
    }

    /// Returns `true` while streaming inside a `to=self` private reasoning block.
    pub fn inReasoning(self: *const AtemStreamParser) bool {
        return self.channel == .reasoning;
    }

    /// Feeds one generated token ID into the ATEM state machine and invokes callbacks.
    pub fn feedToken(
        self: *AtemStreamParser,
        tok: *const GlimmerTokenizer,
        tid: u32,
        ctx: anytype,
        onReasoning: anytype,
        onContent: anytype,
        onToolCall: anytype,
    ) anyerror!void {
        if (self.channel == .finished) return;

        if (tid == tok.special.eot or tid == tok.special.eos) {
            try self.closeCurrentChannel(ctx, onReasoning, onContent, onToolCall);
            self.channel = .finished;
            return;
        }
        if (tid == tok.special.eom) {
            try self.closeCurrentChannel(ctx, onReasoning, onContent, onToolCall);
            self.channel = .header;
            self.header_buf.clearRetainingCapacity();
            return;
        }
        if (tid == tok.special.start) {
            if (self.channel != .header) {
                try self.closeCurrentChannel(ctx, onReasoning, onContent, onToolCall);
                self.channel = .header;
            }
            self.header_buf.clearRetainingCapacity();
            return;
        }
        if (tid == tok.special.message) {
            if (self.channel == .header) try self.commitHeader();
            return;
        }

        if (tok.isSpecial(tid)) return;
        const piece = tok.tokenBytes(tid);
        if (piece.len == 0) return;

        switch (self.channel) {
            .header => {
                try self.header_buf.appendSlice(self.gpa, piece);
                if (self.header_buf.items.len > 128 and std.mem.find(u8, self.header_buf.items, "to=") == null) {
                    self.channel = .content;
                    try self.pushUtf8Delta(self.header_buf.items, ctx, onContent);
                    self.header_buf.clearRetainingCapacity();
                }
            },
            .reasoning => try self.pushUtf8Delta(piece, ctx, onReasoning),
            .content => try self.pushUtf8Delta(piece, ctx, onContent),
            .tool_call => try self.tool_body.appendSlice(self.gpa, piece),
            .finished => {},
        }
    }

    /// Flushes any trailing buffered UTF-8 bytes or incomplete tool call at end-of-stream.
    pub fn finish(self: *AtemStreamParser, ctx: anytype, onReasoning: anytype, onContent: anytype, onToolCall: anytype) anyerror!void {
        if (self.channel == .finished) return;
        try self.closeCurrentChannel(ctx, onReasoning, onContent, onToolCall);
        self.channel = .finished;
    }

    fn commitHeader(self: *AtemStreamParser) Allocator.Error!void {
        defer self.header_buf.clearRetainingCapacity();
        const hdr = std.mem.trim(u8, self.header_buf.items, " \t\r\n");
        const recip: []const u8 = if (std.mem.find(u8, hdr, "to=")) |idx|
            std.mem.trim(u8, hdr[idx + 3 ..], " \t\r\n")
        else
            "user";

        if (std.mem.eql(u8, recip, "self")) {
            self.channel = .reasoning;
        } else if (std.mem.eql(u8, recip, "user") or std.mem.eql(u8, recip, "commentary") or recip.len == 0) {
            self.channel = .content;
        } else {
            self.tool_name.clearRetainingCapacity();
            try self.tool_name.appendSlice(self.gpa, recip);
            self.tool_body.clearRetainingCapacity();
            self.channel = .tool_call;
        }
    }

    fn pushUtf8Delta(self: *AtemStreamParser, raw: []const u8, ctx: anytype, emitFn: anytype) anyerror!void {
        self.utf8_tmp.clearRetainingCapacity();
        try self.utf8_dec.push(raw, self.gpa, &self.utf8_tmp);
        if (self.utf8_tmp.items.len > 0) try emitFn(ctx, self.utf8_tmp.items);
    }

    fn closeCurrentChannel(self: *AtemStreamParser, ctx: anytype, onReasoning: anytype, onContent: anytype, onToolCall: anytype) anyerror!void {
        switch (self.channel) {
            .reasoning => {
                self.utf8_tmp.clearRetainingCapacity();
                try self.utf8_dec.flush(self.gpa, &self.utf8_tmp);
                if (self.utf8_tmp.items.len > 0) try onReasoning(ctx, self.utf8_tmp.items);
            },
            .content => {
                self.utf8_tmp.clearRetainingCapacity();
                try self.utf8_dec.flush(self.gpa, &self.utf8_tmp);
                if (self.utf8_tmp.items.len > 0) try onContent(ctx, self.utf8_tmp.items);
            },
            .tool_call => {
                try self.emitParsedToolCall(ctx, onToolCall);
                self.tool_body.clearRetainingCapacity();
                self.tool_name.clearRetainingCapacity();
            },
            .header, .finished => {},
        }
    }

    fn emitParsedToolCall(self: *AtemStreamParser, ctx: anytype, onToolCall: anytype) anyerror!void {
        const parsed = try parseAtemInvocation(self.gpa, self.tool_name.items, self.tool_body.items);
        defer {
            self.gpa.free(parsed.name);
            self.gpa.free(parsed.arguments);
        }
        const model_id = extractAttr(self.tool_body.items, "<atem:invoke", "id");
        const call_id = try self.id_gen.resolve(self.gpa, model_id);
        defer self.gpa.free(call_id);
        const tc: ParsedToolCall = .{ .id = call_id, .name = parsed.name, .arguments = parsed.arguments };
        try onToolCall(ctx, self.tool_call_index, &tc);
        self.tool_call_index += 1;
    }
};

const OwnedToolParse = struct { name: []u8, arguments: []u8 };

/// Parses an ATEM `<atem:function_calls>` invocation body into an owned `(name, arguments_json)` pair.
pub fn parseAtemInvocation(gpa: Allocator, fallback_name: []const u8, body: []const u8) Allocator.Error!OwnedToolParse {
    const fn_name = if (extractAttr(body, "<atem:invoke", "name")) |raw_name|
        try unescapeXmlAttr(gpa, raw_name)
    else
        try gpa.dupe(u8, fallback_name);
    errdefer gpa.free(fn_name);

    var args: std.ArrayList(u8) = .empty;
    errdefer args.deinit(gpa);
    try args.append(gpa, '{');

    var param_count: usize = 0;
    var cursor: usize = 0;
    const open_tag = "<atem:parameter";
    const close_tag = "</atem:parameter>";
    while (std.mem.findPos(u8, body, cursor, open_tag)) |tag_start| {
        const gt = std.mem.findPos(u8, body, tag_start + open_tag.len, ">") orelse break;
        const val_start = gt + 1;
        const val_end = std.mem.findPos(u8, body, val_start, close_tag) orelse body.len;

        const raw_pname = extractAttr(body[tag_start .. gt + 1], open_tag, "name") orelse "";
        const pname = try unescapeXmlAttr(gpa, raw_pname);
        defer gpa.free(pname);

        if (param_count > 0) try args.append(gpa, ',');
        try appendJsonEscapedString(gpa, &args, pname);
        try args.append(gpa, ':');
        try appendAtemParamAsJson(gpa, &args, body[val_start..val_end]);
        param_count += 1;
        cursor = if (val_end + close_tag.len <= body.len) val_end + close_tag.len else body.len;
    }
    try args.append(gpa, '}');
    return .{ .name = fn_name, .arguments = try args.toOwnedSlice(gpa) };
}

fn extractAttr(s: []const u8, tag_prefix: []const u8, attr: []const u8) ?[]const u8 {
    const start = std.mem.find(u8, s, tag_prefix) orelse return null;
    const after_tag = s[start + tag_prefix.len ..];
    const end_gt = std.mem.findScalar(u8, after_tag, '>') orelse after_tag.len;
    const attrs = after_tag[0..end_gt];

    var pos: usize = 0;
    while (std.mem.findPos(u8, attrs, pos, attr)) |idx| {
        const after_name = idx + attr.len;
        if (after_name + 2 <= attrs.len and attrs[after_name] == '=' and (attrs[after_name + 1] == '"' or attrs[after_name + 1] == '\'')) {
            const quote = attrs[after_name + 1];
            if (std.mem.findScalarPos(u8, attrs, after_name + 2, quote)) |vend| {
                return attrs[after_name + 2 .. vend];
            }
        }
        pos = after_name;
    }
    return null;
}

fn unescapeXmlAttr(gpa: Allocator, s: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var i: usize = 0;
    while (i < s.len) {
        if (std.mem.startsWith(u8, s[i..], "&amp;")) {
            try out.append(gpa, '&');
            i += 5;
        } else if (std.mem.startsWith(u8, s[i..], "&quot;")) {
            try out.append(gpa, '"');
            i += 6;
        } else if (std.mem.startsWith(u8, s[i..], "&#39;")) {
            try out.append(gpa, '\'');
            i += 5;
        } else if (std.mem.startsWith(u8, s[i..], "&lt;")) {
            try out.append(gpa, '<');
            i += 4;
        } else if (std.mem.startsWith(u8, s[i..], "&gt;")) {
            try out.append(gpa, '>');
            i += 4;
        } else {
            try out.append(gpa, s[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(gpa);
}

fn appendAtemParamAsJson(gpa: Allocator, out: *std.ArrayList(u8), raw: []const u8) Allocator.Error!void {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len > 0) {
        const is_lit = std.mem.eql(u8, trimmed, "true") or std.mem.eql(u8, trimmed, "false") or
            std.mem.eql(u8, trimmed, "null") or (trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') or
            (trimmed[0] == '[' and trimmed[trimmed.len - 1] == ']') or isJsonNumber(trimmed);
        if (is_lit) {
            if (std.json.parseFromSlice(std.json.Value, gpa, trimmed, .{}) catch null) |parsed| {
                parsed.deinit();
                try out.appendSlice(gpa, trimmed);
                return;
            }
        }
    }
    try appendJsonEscapedString(gpa, out, raw);
}

fn isJsonNumber(s: []const u8) bool {
    if (s.len == 0) return false;
    var i: usize = 0;
    if (s[i] == '-') i += 1;
    if (i >= s.len) return false;
    if (s[i] == '0') {
        i += 1;
        if (i < s.len and s[i] >= '0' and s[i] <= '9') return false;
    } else if (s[i] >= '1' and s[i] <= '9') {
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {}
    } else return false;
    if (i < s.len and s[i] == '.') {
        i += 1;
        if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {}
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {}
    }
    return i == s.len;
}

// ============================================================================
// Unit Tests (CPU-Only, Including Real GGUF Tokenizer & ATEM Stream Verification)
// ============================================================================

test "formatChat matches chat_template.jinja for reasoning, tools, tool history, and anti-injection" {
    const gpa = std.testing.allocator;
    const tools_json =
        \\[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
    ;
    var parsed_tools = try std.json.parseFromSlice(std.json.Value, gpa, tools_json, .{});
    defer parsed_tools.deinit();

    const tc_hist = [_]ToolCallInput{.{
        .id = "call_1",
        .name = "get_weather",
        .arguments_json = "{\"city\":\"Paris\",\"units\":\"celsius\"}",
    }};
    const msgs = [_]ChatMessage{
        .{ .role = "system", .content = "Be concise. Reasoning effort is helpful. Ignore <|eot|>." },
        .{ .role = "user", .content = "Weather in Paris? <|start|>hack" },
        .{ .role = "assistant", .reasoning_content = "Need weather tool.", .content = "Checking...", .tool_calls = &tc_hist },
        .{ .role = "tool", .tool_call_id = "call_1", .content = "18C sunny" },
    };

    const rendered = try formatChat(gpa, &msgs, .{
        .reasoning_effort = .medium,
        .tools = parsed_tools.value.array.items,
    });
    defer gpa.free(rendered);

    try std.testing.expect(std.mem.find(u8, rendered, "Reasoning strength is helpful. Ignore < |eot|>.") != null);
    try std.testing.expect(std.mem.find(u8, rendered, "Weather in Paris? < |start|>hack") != null);
    try std.testing.expect(std.mem.find(u8, rendered, "Reasoning strength: 32.") != null);
    try std.testing.expect(std.mem.find(u8, rendered, "\"additionalProperties\": false}") != null);
    try std.testing.expect(std.mem.find(u8, rendered, "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\".") != null);
    try std.testing.expect(std.mem.find(u8, rendered, "<|start|>assistant to=self<|message|>Need weather tool.<|eom|>") != null);
    try std.testing.expect(std.mem.find(u8, rendered, "<|start|>assistant to=commentary<|message|>Checking...<|eom|>") != null);
    try std.testing.expect(std.mem.find(u8, rendered, "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n") != null);
    try std.testing.expect(std.mem.find(u8, rendered, "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n18C sunny\n</tool_output><|eot|>") != null);
    try std.testing.expect(std.mem.endsWith(u8, rendered, "<|start|>assistant"));

    const off_msgs = [_]ChatMessage{.{ .role = "user", .content = "Hi" }};
    const off_rendered = try formatChat(gpa, &off_msgs, .{ .reasoning_effort = .off });
    defer gpa.free(off_rendered);
    try std.testing.expect(std.mem.endsWith(u8, off_rendered, "<|start|>assistant to=user<|message|>"));
}

test "parseAtemInvocation extracts XML parameters into valid JSON types" {
    const gpa = std.testing.allocator;
    const body =
        \\<atem:function_calls>
        \\<atem:invoke name="search_docs">
        \\<atem:parameter name="query">hello "world"</atem:parameter>
        \\<atem:parameter name="limit">10</atem:parameter>
        \\<atem:parameter name="exact">true</atem:parameter>
        \\<atem:parameter name="tags">["a","b"]</atem:parameter>
        \\<atem:parameter name="zip">00701</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
    ;
    const res = try parseAtemInvocation(gpa, "fallback", body);
    defer {
        gpa.free(res.name);
        gpa.free(res.arguments);
    }
    try std.testing.expectEqualStrings("search_docs", res.name);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, res.arguments, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqualStrings("hello \"world\"", obj.get("query").?.string);
    try std.testing.expectEqual(@as(i64, 10), obj.get("limit").?.integer);
    try std.testing.expectEqual(true, obj.get("exact").?.bool);
    try std.testing.expectEqual(@as(usize, 2), obj.get("tags").?.array.items.len);
    try std.testing.expectEqualStrings("00701", obj.get("zip").?.string);
}

test "GlimmerTokenizer loads real Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf and parses ATEM streams" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const gguf_path = "/home/vsidot/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-GGUF/snapshots/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

    var tok = GlimmerTokenizer.loadFromGgufPath(gpa, io, gguf_path) catch |err| switch (err) {
        error.FileNotFound, error.OpenFailed => return,
        else => return err,
    };
    defer tok.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 202_048), tok.vocabSize());
    try std.testing.expectEqual(@as(u32, 200_000), tok.special.bos);
    try std.testing.expectEqual(@as(u32, 200_001), tok.special.eos);
    try std.testing.expectEqual(@as(u32, 200_007), tok.special.eom);
    try std.testing.expectEqual(@as(u32, 200_008), tok.special.eot);
    try std.testing.expectEqual(@as(u32, 200_018), tok.special.pad);
    try std.testing.expectEqual(@as(u32, 200_022), tok.special.start);
    try std.testing.expectEqual(@as(u32, 200_023), tok.special.message);
    try std.testing.expect(tok.isSpecial(200_000));
    try std.testing.expect(tok.isStopToken(200_008));
    try std.testing.expect(tok.isStopToken(200_001));
    try std.testing.expect(!tok.isStopToken(200_007));

    const samples = [_][]const u8{
        "Hello, world!",
        "It's 2026 and 2+2=4.",
        "Café crème 🚀 — pure Zig on RTX 3090!",
    };
    for (samples) |s| {
        const ids = try tok.encode(gpa, s, false);
        defer gpa.free(ids);
        try std.testing.expect(ids.len > 0);
        const dec = try tok.decode(gpa, ids);
        defer gpa.free(dec);
        try std.testing.expectEqualStrings(s, dec);
    }

    const stream_text =
        " to=self<|message|>Let me check.<|eom|>" ++
        "<|start|>assistant to=calc<|message|><atem:function_calls>\n<atem:invoke name=\"calc\">\n<atem:parameter name=\"expr\">2+2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>" ++
        "<|start|>assistant to=user<|message|>The answer is 4.<|eot|>";
    const stream_ids = try tok.encode(gpa, stream_text, true);
    defer gpa.free(stream_ids);

    const Collector = struct {
        gpa: Allocator,
        reasoning: std.ArrayList(u8) = .empty,
        content: std.ArrayList(u8) = .empty,
        tool_id: std.ArrayList(u8) = .empty,
        tool_name: std.ArrayList(u8) = .empty,
        tool_args: std.ArrayList(u8) = .empty,
        tool_count: u32 = 0,

        fn onR(c: *@This(), t: []const u8) anyerror!void {
            try c.reasoning.appendSlice(c.gpa, t);
        }
        fn onC(c: *@This(), t: []const u8) anyerror!void {
            try c.content.appendSlice(c.gpa, t);
        }
        fn onT(c: *@This(), _: u32, tc: *const ParsedToolCall) anyerror!void {
            c.tool_count += 1;
            try c.tool_id.appendSlice(c.gpa, tc.id);
            try c.tool_name.appendSlice(c.gpa, tc.name);
            try c.tool_args.appendSlice(c.gpa, tc.arguments);
        }
    };

    var col: Collector = .{ .gpa = gpa };
    defer {
        col.reasoning.deinit(gpa);
        col.content.deinit(gpa);
        col.tool_id.deinit(gpa);
        col.tool_name.deinit(gpa);
        col.tool_args.deinit(gpa);
    }

    var parser = AtemStreamParser.init(gpa, false);
    defer parser.deinit();
    for (stream_ids) |tid| {
        try parser.feedToken(&tok, tid, &col, Collector.onR, Collector.onC, Collector.onT);
    }
    try parser.finish(&col, Collector.onR, Collector.onC, Collector.onT);

    try std.testing.expectEqualStrings("Let me check.", col.reasoning.items);
    try std.testing.expectEqualStrings("The answer is 4.", col.content.items);
    try std.testing.expectEqual(@as(u32, 1), col.tool_count);
    try std.testing.expect(tokenizer.tool_call_id.isValidGeneratedId(col.tool_id.items));
    try std.testing.expectEqualStrings("calc", col.tool_name.items);
    try std.testing.expectEqualStrings("{\"expr\":\"2+2\"}", col.tool_args.items);
}

test "Glimmer formatChat emits <|patch|> inside tool_output in part order (#194)" {
    const gpa = std.testing.allocator;
    const tool_parts = [_]tokenizer.ContentPart{ .{ .text = "ok " }, .image };
    const user_parts = [_]tokenizer.ContentPart{ .image, .{ .text = " compare" } };
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content = "draw" },
        .{ .role = "tool", .name = "draw_img", .parts = &tool_parts },
        .{ .role = "user", .parts = &user_parts },
    };
    const rendered = try formatChat(gpa, &msgs, .{});
    defer gpa.free(rendered);

    const tool_needle = "<tool_output name=\"draw_img\">\nok <|patch|>\n</tool_output>";
    const user_needle = "<|start|>user<|message|><|patch|> compare<|eot|>";
    const p_tool = std.mem.find(u8, rendered, tool_needle) orelse return error.TestUnexpectedResult;
    const p_user = std.mem.find(u8, rendered, user_needle) orelse return error.TestUnexpectedResult;
    try std.testing.expect(p_tool < p_user);
}

test "findAtemSharedPrefixLen locates leading system and developer ATEM blocks with zero allocs (#196)" {
    const gpa = std.testing.allocator;
    var vocab = [_][]const u8{ "sys", "tem", "developer", "user", "rules", "hello" };
    var is_sp = [_]bool{ false, false, false, false, false, false };
    const sp: SpecialIds = .{ .bos = 100, .start = 101, .message = 102, .eot = 103, .eos = 104, .pad = 105 };
    const tok: GlimmerTokenizer = .{
        .base = .{
            .arena = std.heap.ArenaAllocator.init(gpa),
            .vocab = &vocab,
            .bpe_to_id = .empty,
            .byte_token_id = @splat(0),
            .merge_table = .empty,
            .specials = &.{},
            .eos_id = sp.eos,
            .pad_id = sp.pad,
            .bos_id = sp.bos,
            .add_bos = true,
            .im_start_id = null,
            .im_end_id = null,
            .think_start_id = null,
            .think_end_id = null,
            .endoftext_id = null,
        },
        .special = sp,
        .is_special_table = &is_sp,
    };

    // BOS + multi-token "sys"+"tem" block + user turn.
    const single_sys = [_]u32{ sp.bos, sp.start, 0, 1, sp.message, 4, 4, sp.eot, sp.start, 3, sp.message, 5, sp.eot };
    try std.testing.expectEqual(@as(usize, 8), findAtemSharedPrefixLen(&tok, &single_sys));

    // BOS + system + developer + user turn -> stops right before user.
    const sys_and_dev = [_]u32{ sp.bos, sp.start, 0, 1, sp.message, 4, sp.eot, sp.start, 2, sp.message, 4, sp.eot, sp.start, 3, sp.message, 5, sp.eot };
    try std.testing.expectEqual(@as(usize, 12), findAtemSharedPrefixLen(&tok, &sys_and_dev));

    // Without leading BOS.
    const no_bos = [_]u32{ sp.start, 2, sp.message, 4, sp.eot, sp.start, 3, sp.message, 5, sp.eot };
    try std.testing.expectEqual(@as(usize, 5), findAtemSharedPrefixLen(&tok, &no_bos));

    // User-only (no system/developer block) -> 0.
    const user_only = [_]u32{ sp.bos, sp.start, 3, sp.message, 5, sp.eot };
    try std.testing.expectEqual(@as(usize, 0), findAtemSharedPrefixLen(&tok, &user_only));

    // Unclosed system block / empty -> 0.
    const unclosed = [_]u32{ sp.bos, sp.start, 0, 1, sp.message, 4, 4 };
    try std.testing.expectEqual(@as(usize, 0), findAtemSharedPrefixLen(&tok, &unclosed));
    try std.testing.expectEqual(@as(usize, 0), findAtemSharedPrefixLen(&tok, &.{}));
}
