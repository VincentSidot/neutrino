//! QA robustness tests for `vision` (`#108`): image decoder fuzzing across
//! PNG, JPEG, BMP, and PPM headers and malformed payloads.

const std = @import("std");
const image = @import("image.zig");

const testing = std.testing;

fn fuzzImageDecode(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [2048]u8 = undefined;
    const input = buf[0..smith.slice(&buf)];

    var img = image.decode(testing.allocator, input) catch return;
    defer img.deinit(testing.allocator);
    try testing.expect(img.width > 0);
    try testing.expect(img.height > 0);
}

test "fuzz vision image decoder never crashes or leaks" {
    try testing.fuzz({}, fuzzImageDecode, .{
        .corpus = &.{
            "",
            "\x89PNG\r\n\x1a\n",
            "\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00",
            "\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9",
            "BM\x00\x00\x00\x00\x00\x00\x00\x00\x36\x00\x00\x00\x28\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00\x01\x00\x18\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
            "P6\n1 1\n255\n\x10\x20\x30",
            "P6\n999999 999999\n255\n",
        },
    });
}
