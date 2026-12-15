//! QA robustness tests for `audio` (`#108`): WAV decoder fuzzing and
//! exhaustive `OutOfMemory` failure-injection checks.

const std = @import("std");
const wav = @import("wav.zig");

const testing = std.testing;

fn fuzzWavDecode(_: void, smith: *std.testing.Smith) anyerror!void {
    var buf: [2048]u8 = undefined;
    const input = buf[0..smith.slice(&buf)];

    var audio = wav.decodeWav(testing.allocator, input) catch return;
    defer audio.deinit(testing.allocator);
    try testing.expect(audio.sample_rate > 0);
}

test "fuzz wav decoder never crashes or leaks" {
    const valid_pcm = [_]f32{ 0.0, 0.25, -0.5, 0.75 };
    const encoded = try wav.encodePcm16Wav(testing.allocator, &valid_pcm, 16_000);
    defer testing.allocator.free(encoded);

    try testing.fuzz({}, fuzzWavDecode, .{
        .corpus = &.{
            "",
            "RIFF\x24\x00\x00\x00WAVEfmt ",
            "RIFF\xff\xff\xff\xffWAVEfmt \x10\x00\x00\x00\x01\x00\x00\x00\x80\x3e\x00\x00\x00\x00\x00\x00\x02\x00\x10\x00data\x04\x00\x00\x00\x00\x00\x00\x00",
            encoded,
        },
    });
}

fn checkWavDecodeOom(gpa: std.mem.Allocator, bytes: []const u8) error{OutOfMemory}!void {
    var audio = wav.decodeWav(gpa, bytes) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => unreachable,
    };
    defer audio.deinit(gpa);
}

test "wav decode handles every allocation failure without leaking" {
    const samples = [_]f32{ 0.0, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7 };
    const encoded = try wav.encodePcm16Wav(testing.allocator, &samples, 16_000);
    defer testing.allocator.free(encoded);

    try testing.checkAllAllocationFailures(testing.allocator, checkWavDecodeOom, .{encoded});
}
