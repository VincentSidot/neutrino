//! QA robustness tests for `weights` (`#108`): GGUF header fuzzing and
//! exhaustive `OutOfMemory` failure-injection checks.

const std = @import("std");
const gguf = @import("gguf.zig");
const synthetic = @import("testdata/synthetic.zig");

const testing = std.testing;

const fuzz_tensors = [_]synthetic.TensorSpec{
    synthetic.tensorOf("token_embd.weight", .q8_0, &.{ 64, 4 }, 8),
    synthetic.tensorOf("blk.0.attn_norm.weight", .f32, &.{64}, 0),
};

fn fuzzGgufParse(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [2048]u8 = undefined;
    const input = buf[0..smith.slice(&buf)];

    var reader: std.Io.Reader = .fixed(input);
    var diag: gguf.Diagnostic = .{};
    var header = gguf.parse(testing.allocator, &reader, input.len, &diag) catch return;
    defer header.deinit();
    _ = header.findTensor("token_embd.weight");
}

test "fuzz gguf header parser never crashes or leaks" {
    try testing.fuzz({}, fuzzGgufParse, .{
        .corpus = &.{
            "",
            "GGUF",
            "GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
            "GGUF\x03\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00",
            "GGUF\x03\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\xff\xff\xff\xff\x00\x00\x00\x00",
        },
    });
}

fn checkGgufParseOom(gpa: std.mem.Allocator, bytes: []const u8) error{OutOfMemory}!void {
    var reader: std.Io.Reader = .fixed(bytes);
    var header = gguf.parse(gpa, &reader, bytes.len, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => unreachable,
    };
    defer header.deinit();
}

test "gguf parse handles every allocation failure without leaking" {
    var built = try synthetic.build(testing.allocator, .{
        .alignment = 64,
        .tensors = &fuzz_tensors,
        .slack = 128,
    });
    defer built.deinit(testing.allocator);

    try testing.checkAllAllocationFailures(testing.allocator, checkGgufParseOom, .{built.bytes});
}
