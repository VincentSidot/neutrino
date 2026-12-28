//! Lock-light per-request cancellation registry (`#141`).
//!
//! Tracks active HTTP `/v1/chat/completions` and `/v1/completions` requests by
//! client `X-Request-Id` (or server-generated `req_id`) so `POST /v1/cancel`
//! with `{"request_id": "..."}` cancels ONLY the targeted request/sub-agent
//! without disturbing sibling concurrent slots or the parent agent.
//!
//! Zero heap allocations: fixed 64-slot table protected by a short mutex held
//! only on request start, end, and cancel lookup (`< 200 ns`).

const std = @import("std");

/// Maximum simultaneously tracked HTTP generation requests.
pub const max_tracked: usize = 64;
/// Maximum byte length stored for a client `X-Request-Id`.
pub const max_id_len: usize = 128;

const Slot = struct {
    active: bool = false,
    id_len: u8 = 0,
    id_buf: [max_id_len]u8 = undefined,
    flag: ?*std.atomic.Value(bool) = null,
};

/// Thread-safe registry mapping active request IDs to their atomic cancel flags.
pub const CancelRegistry = struct {
    mu: std.Io.Mutex = .init,
    slots: [max_tracked]Slot = @splat(.{}),

    /// Registers `request_id` with `flag`, returning a slot handle to pass to `unregister`.
    /// Returns `null` if `request_id` is empty or the table is full.
    pub fn register(self: *CancelRegistry, io: std.Io, request_id: []const u8, flag: *std.atomic.Value(bool)) ?usize {
        if (request_id.len == 0) return null;
        const n = @min(request_id.len, max_id_len);
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        for (&self.slots, 0..) |*s, i| {
            if (!s.active) {
                s.active = true;
                s.id_len = @intCast(n);
                @memcpy(s.id_buf[0..n], request_id[0..n]);
                s.flag = flag;
                return i;
            }
        }
        return null;
    }

    /// Removes a previously registered slot handle on request completion.
    pub fn unregister(self: *CancelRegistry, io: std.Io, handle: ?usize) void {
        const idx = handle orelse return;
        if (idx >= max_tracked) return;
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.slots[idx].active = false;
        self.slots[idx].id_len = 0;
        self.slots[idx].flag = null;
    }

    /// Returns `true` when at least one active request is registered under `request_id` (`#175`).
    pub fn isActive(self: *CancelRegistry, io: std.Io, request_id: []const u8) bool {
        if (request_id.len == 0) return false;
        const target = request_id[0..@min(request_id.len, max_id_len)];
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        for (&self.slots) |*s| {
            if (!s.active) continue;
            if (std.mem.eql(u8, s.id_buf[0..s.id_len], target)) return true;
        }
        return false;
    }

    /// Cancels every active request matching `request_id`. Returns `true` if at least one matched.
    pub fn cancelById(self: *CancelRegistry, io: std.Io, request_id: []const u8) bool {
        if (request_id.len == 0) return false;
        const target = request_id[0..@min(request_id.len, max_id_len)];
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        var matched = false;
        for (&self.slots) |*s| {
            if (!s.active) continue;
            if (std.mem.eql(u8, s.id_buf[0..s.id_len], target)) {
                if (s.flag) |f| f.store(true, .release);
                matched = true;
            }
        }
        return matched;
    }

    /// Cancels all currently registered active requests (backwards-compatible global cancel).
    pub fn cancelAll(self: *CancelRegistry, io: std.Io) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        var any = false;
        for (&self.slots) |*s| {
            if (!s.active) continue;
            if (s.flag) |f| f.store(true, .release);
            any = true;
        }
        return any;
    }
};

/// Parses optional `request_id` from a `POST /v1/cancel` JSON body (`{}` / empty -> `null`).
pub fn parseCancelRequestId(gpa: std.mem.Allocator, body: []const u8) ?[]u8 {
    const trimmed = std.mem.trim(u8, body, " \t\r\n");
    if (trimmed.len == 0) return null;
    const Payload = struct {
        request_id: ?[]const u8 = null,
    };
    const parsed = std.json.parseFromSlice(Payload, gpa, trimmed, .{
        .ignore_unknown_fields = true,
    }) catch return null;
    defer parsed.deinit();
    const rid = parsed.value.request_id orelse return null;
    if (rid.len == 0) return null;
    return gpa.dupe(u8, rid) catch null;
}

// ---- Unit Tests ------------------------------------------------------------

test "CancelRegistry cancels only targeted request_id without affecting siblings (#141)" {
    const io = std.testing.io;
    var reg: CancelRegistry = .{};
    var flag_a = std.atomic.Value(bool).init(false);
    var flag_b = std.atomic.Value(bool).init(false);

    const ha = reg.register(io, "agent-sub-1", &flag_a);
    const hb = reg.register(io, "agent-sub-2", &flag_b);
    try std.testing.expect(ha != null and hb != null);

    try std.testing.expect(!reg.cancelById(io, "agent-sub-999"));
    try std.testing.expect(!flag_a.load(.acquire));
    try std.testing.expect(!flag_b.load(.acquire));

    try std.testing.expect(reg.cancelById(io, "agent-sub-1"));
    try std.testing.expect(flag_a.load(.acquire));
    try std.testing.expect(!flag_b.load(.acquire));

    reg.unregister(io, ha);
    try std.testing.expect(!reg.cancelById(io, "agent-sub-1"));
    try std.testing.expect(reg.cancelAll(io));
    try std.testing.expect(flag_b.load(.acquire));
    reg.unregister(io, hb);
}

test "parseCancelRequestId handles empty body and JSON request_id (#141)" {
    const gpa = std.testing.allocator;
    try std.testing.expect(parseCancelRequestId(gpa, "") == null);
    try std.testing.expect(parseCancelRequestId(gpa, "  {}  ") == null);
    const id = parseCancelRequestId(gpa, "{\"request_id\":\"tau-a1-42\"}").?;
    defer gpa.free(id);
    try std.testing.expectEqualStrings("tau-a1-42", id);
}
