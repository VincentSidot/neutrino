//! The embedding and first layer of Inkling 2 Mini on the real weights
//! (`zig build test-ref`): every named tensor of the reference, at every
//! position of prompt p1, against the CPU twin; then the GPU kernels against
//! the CPU twin, bit for bit.
//!
//! Needs the weights file and the reference dumps (`-Dmodel`, `-Dref`);
//! skipped when either is missing. Machine safety (AGENTS.md): 1.1 GB of
//! weights plus one CUDA context, about 1.4 GiB on the card.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const validate = @import("validate");
const options = @import("ref_options");
const probe = @import("models").inkling_first_layer;

const layout = probe.layout;
const ptx: [:0]const u8 = @embedFile("kernels_ptx");
const vram_limit: u64 = 22 << 30;
const testing = std.testing;
const io = testing.io;

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

/// One operation whose result the reference exposes.
const Tap = struct {
    /// Reference tensor name, without the slot suffix.
    name: []const u8,
    /// Which tensor of that name within the visit (names repeat).
    occurrence: u32,
    /// Reference cache slot of the visit, -1 outside layers.
    slot: i32,
    register: []const u8,
    offset: u64,
    bytes: u64,
};

/// Every operation of the probe that has an output register, in order.
const taps: []const Tap = blk: {
    @setEvalBranchQuota(1_000_000);
    var list: []const Tap = &.{};
    for (layout.model_bound.visits) |entry| {
        const slot: i32 = if (entry.visit.layer) |idx| @intCast(idx) else -1;
        for (entry.visit.block.ops, 0..) |op, op_idx| {
            const register = op.output orelse continue;
            var occurrence: u32 = 0;
            for (entry.visit.block.ops[0..op_idx]) |earlier| {
                if (earlier.output != null and std.mem.eql(u8, earlier.name, op.name)) occurrence += 1;
            }
            const info = layout.register(register);
            list = list ++ [_]Tap{.{ .name = op.name, .occurrence = occurrence, .slot = slot, .register = register, .offset = info.offset, .bytes = info.row_bytes }};
        }
    }
    break :blk list;
};

/// The reference tensor a tap corresponds to at `position`, if the dump has it.
fn referenceOf(dump: *const validate.Dump, tap: Tap, position: u32) ?validate.dump.Tensor {
    var seen: u32 = 0;
    for (dump.manifest.tensors) |tensor| {
        if (tensor.position != position or tensor.slot != tap.slot) continue;
        if (!std.mem.eql(u8, tensor.baseName(), tap.name)) continue;
        if (seen == tap.occurrence) return tensor;
        seen += 1;
    }
    return null;
}

/// Registers that hold one row per selected expert, in routing order.
fn perExpert(register: []const u8) bool {
    for ([_][]const u8{ "moe_wscaled", "moe_gate_up", "moe_hidden", "moe_down", "moe_weighted" }) |name| {
        if (std.mem.eql(u8, register, name)) return true;
    }
    return false;
}

/// Name of the register that holds byte `offset` of the register arena.
fn registerAt(offset: usize) []const u8 {
    var name: []const u8 = "(padding)";
    inline for (layout.model_bound.model.registers) |reg| {
        const info = comptime layout.register(reg.name);
        if (offset >= info.offset and offset < info.offset + info.row_bytes) name = reg.name;
    }
    return name;
}

/// Worst agreement of one tap over the positions compared.
const Agreement = struct {
    compared: u32 = 0,
    worst_rel_rms: f64 = 0,
    worst_cosine: f64 = 1,
    worst_position: u32 = 0,
    int_differ: u64 = 0,
};

fn loadArena(gpa: std.mem.Allocator) !?[]align(runtime.layout.buffer_align) u8 {
    var diag: weights.gguf.Diagnostic = .{};
    var header = weights.gguf.parseFile(gpa, io, .cwd(), options.model_path, &diag) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("skipped: no weights file at {s}\n", .{options.model_path});
            return null;
        },
        else => |other| return other,
    };
    defer header.deinit();
    try weights.verify(&header, probe.bound.prof, &diag);

    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), layout.weights_bytes);
    errdefer gpa.free(arena);
    @memset(arena, 0);
    const file = try std.Io.Dir.cwd().openFile(io, options.model_path, .{});
    defer file.close(io);
    try weights.arena.read(io, file, header.data_offset, layout.placements, arena);
    return arena;
}

test "first layer: every reference tensor, every position; then the GPU against the CPU twin" {
    const gpa = testing.allocator;
    const arena = try loadArena(gpa) orelse return error.SkipZigTest;
    defer gpa.free(arena);
    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "p1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => {
            std.debug.print("skipped: no reference dump at {s}\n", .{dump_path});
            return error.SkipZigTest;
        },
        else => |other| return other,
    };
    defer dump.deinit();
    const tokens = dump.manifest.tokens;

    const twin = try runtime.cpu.Engine(layout).create(gpa, arena);
    defer twin.destroy();

    try cuda.init();
    const device = try cuda.Device.get(0);
    const context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));
    var gpu = try engine.Engine(layout).init(ptx, arena, .{ .vram_limit = vram_limit, .mega = .{ .workers = sms } });
    defer gpu.deinit();
    std.debug.print("first layer: {d} ops per token, {d} MB of weights, {d} reference tensors per position\n", .{
        layout.launches(.ops).len, layout.weights_bytes / 1_000_000, taps.len,
    });

    const top_k = probe.dims.top_k;
    const topk_info = comptime layout.register("moe_topk");
    var experts_only_reference: u32 = 0;
    const aligned_ref = try gpa.alloc(f32, top_k * 2 * probe.dims.d_model);
    defer gpa.free(aligned_ref);
    const aligned_ours = try gpa.alloc(f32, top_k * 2 * probe.dims.d_model);
    defer gpa.free(aligned_ours);

    var agreement: [taps.len]Agreement = @splat(.{});
    var gpu_first_diff: ?struct { position: u32, register: []const u8, state: bool } = null;
    const device_registers = try gpa.alloc(u8, layout.registers_bytes);
    defer gpa.free(device_registers);
    const device_state = try gpa.alloc(u8, layout.state_bytes);
    defer gpa.free(device_state);

    for (tokens, 0..) |token, index| {
        const position: u32 = @intCast(index);
        const token_id: u32 = @intCast(token);

        twin.register("tokens")[0] = @bitCast(token_id);
        twin.run(.ops, 1);

        // The experts each side selected at this position.
        var our_topk: [top_k]u32 = undefined;
        @memcpy(std.mem.asBytes(&our_topk), twin.registers[topk_info.offset..][0..@sizeOf([top_k]u32)]);
        const ref_topk: []const i32 = for (taps) |tap| {
            if (!std.mem.eql(u8, tap.register, "moe_topk")) continue;
            const tensor = referenceOf(&dump, tap, position) orelse return error.UnexpectedReferenceTensor;
            break std.mem.bytesAsSlice(i32, dump.bytes(tensor));
        } else return error.UnexpectedReferenceTensor;
        for (ref_topk) |expert| {
            if (std.mem.findScalar(u32, &our_topk, @intCast(expert)) == null) experts_only_reference += 1;
        }

        // The CPU twin against the reference.
        for (taps, &agreement) |tap, *seen| {
            const tensor = referenceOf(&dump, tap, position) orelse continue;
            const ours = twin.registers[tap.offset..][0..@min(tap.bytes, tensor.bytes)];
            seen.compared += 1;
            if (std.mem.eql(u8, tensor.dtype, "i32")) {
                const want = std.mem.bytesAsSlice(i32, dump.bytes(tensor));
                const have = std.mem.bytesAsSlice(i32, @as([]align(4) const u8, @alignCast(ours)));
                for (want, have) |lhs, rhs| seen.int_differ += @intFromBool(lhs != rhs);
                continue;
            }
            if (perExpert(tap.register) and tensor.elems() % top_k != 0) return error.UnexpectedReferenceTensor;
            if (!std.mem.eql(u8, tensor.dtype, "f32") or tensor.bytes > tap.bytes) return error.UnexpectedReferenceTensor;
            const theirs = dump.floats(tensor);
            const mine = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(ours)));
            // Tensors with one row per selected expert are in routing order.
            // Two experts of nearly equal probability may come out in the
            // other order, or the last one may differ, on either side: the
            // reference's own noise is enough for that. Compare expert by
            // expert, and count the experts only one side selected.
            const result = if (perExpert(tap.register)) blk: {
                const rows = theirs.len / top_k;
                var count: usize = 0;
                for (ref_topk, 0..) |expert, ref_pick| {
                    const our_pick = std.mem.findScalar(u32, &our_topk, @intCast(expert)) orelse continue;
                    @memcpy(aligned_ref[count * rows ..][0..rows], theirs[ref_pick * rows ..][0..rows]);
                    @memcpy(aligned_ours[count * rows ..][0..rows], mine[our_pick * rows ..][0..rows]);
                    count += 1;
                }
                break :blk validate.metrics.diff(aligned_ref[0 .. count * rows], aligned_ours[0 .. count * rows]);
            } else validate.metrics.diff(theirs, mine);
            seen.worst_cosine = @min(seen.worst_cosine, result.cosine);
            if (result.rel_rms >= seen.worst_rel_rms) {
                seen.worst_rel_rms = result.rel_rms;
                seen.worst_position = position;
            }
        }

        // The GPU against the CPU twin: every register and all the state.
        try gpu.writeRegister("tokens", std.mem.asBytes(&token_id));
        try gpu.run(.ops);
        try cuda.memory.copyDtoH(device_registers, gpu.registers);
        try gpu.readState(device_state);
        if (gpu_first_diff == null) {
            if (std.mem.findDiff(u8, twin.registers, device_registers)) |byte| {
                gpu_first_diff = .{ .position = position, .register = registerAt(byte), .state = false };
            } else if (std.mem.findDiff(u8, twin.state, device_state)) |_| {
                gpu_first_diff = .{ .position = position, .register = "(state)", .state = true };
            }
        }
    }

    std.debug.print("  tensor                     slot   n   worst rel RMS (pos)   min cosine\n", .{});
    var failed = false;
    for (taps, agreement) |tap, seen| {
        if (seen.compared == 0) {
            std.debug.print("  {s:<26} {d:>4}   -   not in the dump\n", .{ tap.name, tap.slot });
            continue;
        }
        const is_int = std.mem.eql(u8, tap.register, "moe_topk");
        if (is_int) {
            // Order and the last pick depend on near-ties; what must hold is
            // that almost all selected experts are the same.
            std.debug.print("  {s:<26} {d:>4} {d:>3}   {d} of {d} positions in another order, {d} experts selected by the reference only\n", .{
                tap.name, tap.slot, seen.compared, seen.int_differ, seen.compared * top_k, experts_only_reference,
            });
            failed = failed or experts_only_reference * 16 > seen.compared * top_k;
            continue;
        }
        // The reference's own configurations differ by a few percent on layer
        // outputs (architecture.md section 12): this is the bound for a match.
        const within = seen.worst_rel_rms < 0.05 and seen.worst_cosine > 0.995;
        failed = failed or !within;
        std.debug.print("  {s:<26} {d:>4} {d:>3}   {e:>10.2} ({d})        {d:.6}{s}\n", .{
            tap.name, tap.slot, seen.compared, seen.worst_rel_rms, seen.worst_position, seen.worst_cosine, if (within) "" else "   <-- outside tolerance",
        });
    }
    if (gpu_first_diff) |diff| {
        std.debug.print("  GPU ops against the CPU twin: first difference at position {d} in {s}\n", .{ diff.position, diff.register });
    } else {
        std.debug.print("  GPU ops against the CPU twin: every register and the state identical at {d} positions\n", .{tokens.len});
    }
    try testing.expect(!failed);
    try testing.expect(gpu_first_diff == null);
}
