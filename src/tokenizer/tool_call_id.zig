//! Shared conversation-unique tool-call ID generator (`#195`).
//!
//! Used by every LLM family (`Qwen4`, `NemoChonk` / Tekken v15, `Muse-Glimmer` / ATEM)
//! and `chat_http` so tool-call IDs never reset to `call_1` across turns:
//! - Generates 9-character base62 alphanumeric IDs (`[0-9A-Za-z]{9}`, Mistral format,
//!   e.g. `2BvuO1NRS`; `62^9 ≈ 1.35e16` space) seeded per instance from OS entropy
//!   (`getrandom(2)`) without any global mutable state.
//! - Keeps a model-emitted ID verbatim **only** when it is non-empty and does not
//!   collide with any earlier message ID (`tool_calls[*].id`, `tool.tool_call_id`)
//!   or any earlier call in the same response; otherwise replaces it with a fresh
//!   unique 9-character ID.

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

/// Length of generated tool-call IDs (Mistral 9-char alphanumeric format).
pub const id_len: usize = 9;

const alphabet: *const [62]u8 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// Returns `true` iff `s` matches the generated 9-character ASCII alphanumeric format.
pub fn isValidGeneratedId(s: []const u8) bool {
    if (s.len != id_len) return false;
    for (s) |c| {
        if (!std.ascii.isAlphanumeric(c)) return false;
    }
    return true;
}

/// Request- or parser-scoped generator guaranteeing conversation-unique tool-call IDs.
pub const ToolCallIdGen = struct {
    prng: std.Random.DefaultPrng,
    used: std.StringHashMapUnmanaged(void) = .empty,

    /// Initializes a generator seeded from OS CSPRNG entropy mixed with `extra_seed`.
    pub fn init(extra_seed: u64) ToolCallIdGen {
        return .{ .prng = std.Random.DefaultPrng.init(osEntropySeed(extra_seed)) };
    }

    /// Initializes a deterministic generator from an explicit seed (for unit tests).
    pub fn initSeeded(seed: u64) ToolCallIdGen {
        return .{ .prng = std.Random.DefaultPrng.init(seed) };
    }

    /// Releases all recorded ID strings and the internal hash map.
    pub fn deinit(self: *ToolCallIdGen, gpa: Allocator) void {
        var it = self.used.keyIterator();
        while (it.next()) |key| gpa.free(key.*);
        self.used.deinit(gpa);
    }

    /// Records an existing ID from an earlier message in the conversation so future
    /// calls in this response never reuse it.
    pub fn recordExisting(self: *ToolCallIdGen, gpa: Allocator, id: []const u8) Allocator.Error!void {
        const trimmed = std.mem.trim(u8, id, " \t\r\n");
        if (trimmed.len == 0) return;
        if (self.used.contains(trimmed)) return;
        const owned = try gpa.dupe(u8, trimmed);
        errdefer gpa.free(owned);
        try self.used.put(gpa, owned, {});
    }

    /// Generates and records a fresh unique 9-character alphanumeric ID.
    pub fn next(self: *ToolCallIdGen, gpa: Allocator) Allocator.Error![]u8 {
        var buf: [id_len]u8 = undefined;
        while (true) {
            fillRandomId(&self.prng, &buf);
            if (!self.used.contains(&buf)) break;
        }
        const key_owned = try gpa.dupe(u8, &buf);
        errdefer gpa.free(key_owned);
        const ret = try gpa.dupe(u8, &buf);
        errdefer gpa.free(ret);
        try self.used.put(gpa, key_owned, {});
        return ret;
    }

    /// Resolves one tool call's ID: keeps `model_id` verbatim when non-empty and
    /// unused by any earlier message or earlier call in this answer; otherwise
    /// returns a fresh unique 9-character alphanumeric ID.
    pub fn resolve(self: *ToolCallIdGen, gpa: Allocator, model_id: ?[]const u8) Allocator.Error![]u8 {
        if (model_id) |raw| {
            const trimmed = std.mem.trim(u8, raw, " \t\r\n");
            if (trimmed.len > 0 and !self.used.contains(trimmed)) {
                const key_owned = try gpa.dupe(u8, trimmed);
                errdefer gpa.free(key_owned);
                const ret = try gpa.dupe(u8, trimmed);
                errdefer gpa.free(ret);
                try self.used.put(gpa, key_owned, {});
                return ret;
            }
        }
        return self.next(gpa);
    }
};

fn fillRandomId(prng: *std.Random.DefaultPrng, out: *[id_len]u8) void {
    const rng = prng.random();
    for (out) |*dst| {
        dst.* = alphabet[rng.uintLessThan(u8, alphabet.len)];
    }
}

fn osEntropySeed(extra_seed: u64) u64 {
    var seed_bytes: [8]u8 = @splat(0);
    if (comptime builtin.os.tag == .linux) {
        var off: usize = 0;
        while (off < seed_bytes.len) {
            const rc = std.os.linux.getrandom(seed_bytes[off..].ptr, seed_bytes.len - off, 0);
            const signed: isize = @bitCast(rc);
            if (signed < 0) {
                if (std.os.linux.errno(rc) == .INTR) continue;
                break;
            }
            if (signed == 0) break;
            off += @intCast(signed);
        }
    }
    var seed = std.mem.readInt(u64, &seed_bytes, .little);
    seed ^= extra_seed *% 0x9e37_79b9_7f4a_7c15;
    if (seed == 0) seed = 0x243f_6a88_85a3_08d3;
    return seed;
}

test "ToolCallIdGen generates 9-char alphanumeric IDs distinct across answers and calls (#195)" {
    const gpa = std.testing.allocator;

    // Two answers in a row (separate generators) produce distinct valid 9-char IDs.
    var turn1 = ToolCallIdGen.init(0);
    defer turn1.deinit(gpa);
    var turn2 = ToolCallIdGen.init(0);
    defer turn2.deinit(gpa);

    const a1 = try turn1.resolve(gpa, null);
    defer gpa.free(a1);
    const a2 = try turn2.resolve(gpa, null);
    defer gpa.free(a2);

    try std.testing.expect(isValidGeneratedId(a1));
    try std.testing.expect(isValidGeneratedId(a2));
    try std.testing.expect(!std.mem.eql(u8, a1, a2));

    // Multiple calls in one answer all get distinct valid 9-char IDs.
    const c1 = try turn1.resolve(gpa, null);
    defer gpa.free(c1);
    const c2 = try turn1.resolve(gpa, null);
    defer gpa.free(c2);
    try std.testing.expect(isValidGeneratedId(c1));
    try std.testing.expect(isValidGeneratedId(c2));
    try std.testing.expect(!std.mem.eql(u8, a1, c1));
    try std.testing.expect(!std.mem.eql(u8, c1, c2));
}

test "ToolCallIdGen keeps unique model IDs and replaces collisions (#195)" {
    const gpa = std.testing.allocator;

    var gen = ToolCallIdGen.initSeeded(0x195_C0DE);
    defer gen.deinit(gpa);

    // Record IDs from earlier conversation turns.
    try gen.recordExisting(gpa, "call_1");
    try gen.recordExisting(gpa, "2BvuO1NRS");

    // Unique model-emitted ID is preserved verbatim.
    const kept = try gen.resolve(gpa, "myModel99");
    defer gpa.free(kept);
    try std.testing.expectEqualStrings("myModel99", kept);

    // Repeating that same model ID within the same answer is replaced.
    const dup_same = try gen.resolve(gpa, "myModel99");
    defer gpa.free(dup_same);
    try std.testing.expect(isValidGeneratedId(dup_same));
    try std.testing.expect(!std.mem.eql(u8, "myModel99", dup_same));

    // Colliding with an earlier turn's ID is replaced with a fresh 9-char ID.
    const dup_hist1 = try gen.resolve(gpa, "call_1");
    defer gpa.free(dup_hist1);
    try std.testing.expect(isValidGeneratedId(dup_hist1));
    try std.testing.expect(!std.mem.eql(u8, "call_1", dup_hist1));

    const dup_hist2 = try gen.resolve(gpa, "2BvuO1NRS");
    defer gpa.free(dup_hist2);
    try std.testing.expect(isValidGeneratedId(dup_hist2));
    try std.testing.expect(!std.mem.eql(u8, "2BvuO1NRS", dup_hist2));

    // Blank / whitespace model ID falls back to fresh 9-char ID.
    const blank = try gen.resolve(gpa, "   ");
    defer gpa.free(blank);
    try std.testing.expect(isValidGeneratedId(blank));
}

fn checkToolCallIdGenOom(gpa: Allocator) Allocator.Error!void {
    var gen = ToolCallIdGen.initSeeded(42);
    defer gen.deinit(gpa);
    try gen.recordExisting(gpa, "prev_id");
    const id1 = try gen.resolve(gpa, "prev_id");
    defer gpa.free(id1);
    const id2 = try gen.resolve(gpa, "fresh_id");
    defer gpa.free(id2);
}

test "ToolCallIdGen handles every OOM without leaking (#195)" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkToolCallIdGenOom, .{});
}
