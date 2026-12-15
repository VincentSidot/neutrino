//! QA robustness tests for `serve` (`#108`): parser fuzzing (`ChatRequest`,
//! `tool_call`, HTTP transport validators), exhaustive `OutOfMemory` failure
//! injection, and steady-state zero-allocation guards on hot formatting paths.

const std = @import("std");
const openai = @import("openai.zig");
const tool_call = @import("tool_call.zig");
const transport = @import("http_transport.zig");
const log_mod = @import("log.zig");

const testing = std.testing;
const Allocator = std.mem.Allocator;

fn fuzzChatRequestJson(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [2048]u8 = undefined;
    const input = buf[0..smith.slice(&buf)];

    const parsed = std.json.parseFromSlice(openai.ChatRequest, testing.allocator, input, .{
        .ignore_unknown_fields = true,
    }) catch return;
    defer parsed.deinit();

    var stops_buf: [openai.max_stop_sequences][]const u8 = undefined;
    _ = openai.extractStopSequences(parsed.value.stop, &stops_buf);
    _ = openai.toolsEnabled(parsed.value);
    for (parsed.value.messages) |m| {
        if (try openai.extractMessageText(testing.allocator, m.content)) |txt| {
            testing.allocator.free(txt);
        }
    }
}

test "fuzz OpenAI ChatRequest parser never crashes or leaks" {
    try testing.fuzz({}, fuzzChatRequestJson, .{
        .corpus = &.{
            "",
            "{}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}",
            "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}],\"stop\":[\"a\",\"b\"],\"allowed_tools\":[\"read\"],\"tool_mode\":\"auto\"}",
            "{\"messages\":[{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{}\"}}]}]}",
        },
    });
}

fn fuzzToolCallParser(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [1024]u8 = undefined;
    const input = buf[0..smith.slice(&buf)];

    if (try tool_call.parseToolCallBody(testing.allocator, input, 0)) |*tc| {
        var owned = tc.*;
        owned.deinit(testing.allocator);
    }

    var sp = tool_call.StreamParser.init(testing.allocator, true);
    defer sp.deinit();

    const Sink = struct {
        text_bytes: usize = 0,
        call_count: usize = 0,

        fn onText(self: *@This(), slice: []const u8) anyerror!void {
            self.text_bytes += slice.len;
        }

        fn onCall(self: *@This(), _: u32, call: *const tool_call.ToolCall) anyerror!void {
            _ = call.name;
            self.call_count += 1;
        }
    };
    var sink: Sink = .{};

    // Feed in small irregular slices to exercise split-tag boundaries.
    var pos: usize = 0;
    var step: usize = 1;
    while (pos < input.len) {
        const end = @min(input.len, pos + step);
        try sp.feed(input[pos..end], &sink, Sink.onText, Sink.onCall);
        pos = end;
        step = if (step >= 7) 1 else step + 2;
    }
    try sp.finish(&sink, Sink.onText, Sink.onCall);
}

test "fuzz tool_call parser and streaming boundaries" {
    try testing.fuzz({}, fuzzToolCallParser, .{
        .corpus = &.{
            "",
            "plain text without tool calls",
            "<tool_call><function=read><parameter=path>/etc/hosts</parameter></function></tool_call>",
            "<tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>",
            "<tool_call><function=broken><parameter=x>unclosed",
        },
    });
}

fn fuzzHttpValidators(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [256]u8 = undefined;
    const input = buf[0..smith.slice(&buf)];

    _ = transport.isAllowedHost(input, "127.0.0.1", 8081);
    _ = transport.isAllowedControlOrigin(input, "127.0.0.1", 8081);
    _ = transport.isJsonContentType(input);
    _ = transport.checkBearerAuth(input, "secret-key-123");
}

test "fuzz HTTP security header validators" {
    try testing.fuzz({}, fuzzHttpValidators, .{
        .corpus = &.{
            "",
            "127.0.0.1:8081",
            "http://localhost:8081",
            "application/json; charset=utf-8",
            "Bearer secret-key-123",
            "evil.example.com:8081",
        },
    });
}

fn checkFormatSseOom(gpa: Allocator) Allocator.Error!void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try openai.formatChatSseChunk(gpa, &out, 42, 1_700_000_000, .content, "Hello \"world\"\nline2");
    try openai.formatChatSseChunk(gpa, &out, 42, 1_700_000_000, .reasoning, "thinking...");
}

fn checkParseToolCallOom(gpa: Allocator) Allocator.Error!void {
    const body =
        \\<function=edit>
        \\<parameter=path>src/main.zig</parameter>
        \\<parameter=old_text>foo</parameter>
        \\<parameter=new_text>bar</parameter>
        \\</function>
    ;
    if (try tool_call.parseToolCallBody(gpa, body, 1)) |*tc| {
        var owned = tc.*;
        owned.deinit(gpa);
    }
}

test "serve SSE formatting and tool_call parsing handle every OOM without leaking" {
    try testing.checkAllAllocationFailures(testing.allocator, checkFormatSseOom, .{});
    try testing.checkAllAllocationFailures(testing.allocator, checkParseToolCallOom, .{});
}

test "serve SSE hot formatting allocates zero bytes in steady state" {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    try out.ensureTotalCapacity(testing.allocator, 1024);

    // After capacity reservation, steady-state per-token formatting must never touch the heap.
    var no_alloc = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    const forbidden = no_alloc.allocator();

    for (0..64) |i| {
        out.clearRetainingCapacity();
        try openai.formatChatSseChunk(
            forbidden,
            &out,
            @intCast(i),
            1_700_000_000,
            if ((i & 1) == 0) .content else .reasoning,
            "steady-state token chunk \"quoted\"\n",
        );
        try testing.expect(out.items.len > 0);
    }
    try testing.expectEqual(@as(usize, 0), no_alloc.allocations);
}

test "serve log filter parsing and evaluation allocate zero bytes" {
    const filter = try log_mod.Filter.parse("info,http=debug,vram=warn");
    try testing.expect(filter.allows(.debug, "http"));
    try testing.expect(!filter.allows(.info, "vram"));
    try testing.expect(filter.allows(.warn, "vram"));
}
