//! Kernel launches. `launch` builds the `void**` parameter array of
//! `cuLaunchKernel` from a tuple or struct of arguments at comptime.

const std = @import("std");
const driver = @import("driver.zig");

const Error = driver.Error;
const check = driver.check;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;

/// Grid or block dimensions.
pub const Dim3 = struct {
    x: u32 = 1,
    y: u32 = 1,
    z: u32 = 1,
};

/// Launch geometry, dynamic shared memory and stream.
pub const LaunchConfig = struct {
    grid: Dim3,
    block: Dim3,
    /// Dynamic shared memory per block, in bytes.
    shared_bytes: u32 = 0,
    /// `null`: legacy default stream.
    stream: ?Stream = null,
};

/// `cuLaunchKernel` with a prepared parameter array: `params[i]` points at
/// the value of kernel parameter `i`. The driver copies the values before
/// returning, so they only need to live for the call.
pub fn launchRaw(func: Function, config: LaunchConfig, params: []const ?*anyopaque) Error!void {
    try check(driver.cuLaunchKernel(
        func.handle,
        config.grid.x,
        config.grid.y,
        config.grid.z,
        config.block.x,
        config.block.y,
        config.block.z,
        config.shared_bytes,
        Stream.raw(config.stream),
        if (params.len == 0) null else params.ptr,
        null,
    ));
}

/// Launches `func` with `args`, a tuple or struct whose fields are the kernel
/// parameters in order. Each field must have the size and layout of the
/// kernel parameter: integers, floats, enums with an explicit tag, pointers
/// (device addresses are `DevicePtr`, a u64), vectors, and extern or packed
/// structs. Untyped literals are rejected: write `@as(u32, 5)`.
pub fn launch(func: Function, config: LaunchConfig, args: anytype) Error!void {
    var pack: ArgPack(@TypeOf(args)) = .init(args);
    const params = pack.pointers();
    try launchRaw(func, config, &params);
}

/// Owns copies of the kernel arguments `Args` (a tuple or struct type) and
/// hands out the pointer array `cuLaunchKernel` reads.
pub fn ArgPack(comptime Args: type) type {
    const info = switch (@typeInfo(Args)) {
        .@"struct" => |s| s,
        else => @compileError("kernel arguments must be a tuple or struct, got " ++ @typeName(Args)),
    };
    const types = info.field_types;
    for (info.field_names, types) |name, T| checkArgType(name, T);

    return struct {
        /// The argument values, one runtime field per kernel parameter.
        values: Values,

        const Self = @This();
        const Values = @Tuple(types);

        /// Number of kernel parameters.
        pub const len = types.len;

        /// Copies `args` (comptime fields included) into runtime storage.
        pub fn init(args: Args) Self {
            var values: Values = undefined;
            inline for (info.field_names, 0..) |name, i| values[i] = @field(args, name);
            return .{ .values = values };
        }

        /// Pointer to each stored value, in parameter order. Valid while
        /// `self` does not move.
        pub fn pointers(self: *Self) [len]?*anyopaque {
            var ptrs: [len]?*anyopaque = undefined;
            inline for (0..len) |i| ptrs[i] = @ptrCast(&self.values[i]);
            return ptrs;
        }
    };
}

fn checkArgType(comptime name: []const u8, comptime T: type) void {
    const allowed = switch (@typeInfo(T)) {
        .int, .float, .vector => true,
        .pointer => |p| p.size != .slice,
        .optional => |o| @typeInfo(o.child) == .pointer and @typeInfo(o.child).pointer.size != .slice,
        .@"enum" => |e| e.tag_type != comptime_int,
        .@"struct" => |s| s.layout != .auto,
        else => false,
    };
    if (!allowed) @compileError("kernel argument '" ++ name ++ "' has type " ++ @typeName(T) ++
        ", which has no defined kernel ABI (use a sized integer/float, DevicePtr, or an extern struct)");
}

test "ArgPack points at a copy of each tuple argument, in order" {
    const x: u64 = 0xdead_beef_0000_1000;
    const count: u32 = 1 << 20;
    var pack: ArgPack(@TypeOf(.{ x, count, @as(f32, 1.5), @as(u8, 7) })) = .init(.{ x, count, @as(f32, 1.5), @as(u8, 7) });
    const ptrs = pack.pointers();
    try std.testing.expectEqual(4, ptrs.len);
    try std.testing.expectEqual(x, @as(*const u64, @ptrCast(@alignCast(ptrs[0]))).*);
    try std.testing.expectEqual(count, @as(*const u32, @ptrCast(@alignCast(ptrs[1]))).*);
    try std.testing.expectEqual(@as(f32, 1.5), @as(*const f32, @ptrCast(@alignCast(ptrs[2]))).*);
    try std.testing.expectEqual(@as(u8, 7), @as(*const u8, @ptrCast(ptrs[3])).*);
    // Each pointer targets the pack's own storage, not the caller's values.
    try std.testing.expectEqual(@intFromPtr(&pack.values[1]), @intFromPtr(ptrs[1]));
    try std.testing.expect(@intFromPtr(ptrs[0]) != @intFromPtr(&x));
}

test "ArgPack takes a struct in declaration order" {
    const Params = extern struct { low: u32, high: u32 };
    const Args = struct { out: u64, params: Params, scale: f32 };
    var pack: ArgPack(Args) = .init(.{ .out = 42, .params = .{ .low = 1, .high = 2 }, .scale = -0.0 });
    const ptrs = pack.pointers();
    try std.testing.expectEqual(3, ptrs.len);
    try std.testing.expectEqual(@as(u64, 42), @as(*const u64, @ptrCast(@alignCast(ptrs[0]))).*);
    const params: *const Params = @ptrCast(@alignCast(ptrs[1]));
    try std.testing.expectEqual(@as(u32, 2), params.high);
    const scale: *const f32 = @ptrCast(@alignCast(ptrs[2]));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(scale.*)));
}

test "ArgPack of no arguments" {
    var pack: ArgPack(@TypeOf(.{})) = .init(.{});
    const ptrs = pack.pointers();
    try std.testing.expectEqual(0, ptrs.len);
}

test "ArgPack stores comptime-known tuple fields at runtime" {
    var pack: ArgPack(@TypeOf(.{ @as(u32, 3), @as(i64, -4) })) = .init(.{ @as(u32, 3), @as(i64, -4) });
    const ptrs = pack.pointers();
    try std.testing.expectEqual(@as(i64, -4), @as(*const i64, @ptrCast(@alignCast(ptrs[1]))).*);
    // Writable storage: the driver reads it, nothing writes it, but it must
    // not live in read-only comptime memory.
    pack.values[0] = 9;
    try std.testing.expectEqual(@as(u32, 9), @as(*const u32, @ptrCast(@alignCast(ptrs[0]))).*);
}
