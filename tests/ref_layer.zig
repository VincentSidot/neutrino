//! A model or a probe of Inkling 2 Mini on the real weights, against the
//! reference dumps: every named tensor of the reference, at every visit and
//! every position of prompt p1, against the CPU twin; the logits; then the
//! GPU kernels against the CPU twin, bit for bit.
//!
//! `zig build test-layer` runs it on the embedding and first layer,
//! `zig build test-inkling` on the whole model (`harness_options.model`).
//!
//! Needs the weights file and the reference dumps (`-Dmodel`, `-Dref`);
//! skipped when either is missing. Machine safety (AGENTS.md): the weights
//! arena plus one CUDA context: 1.4 GiB on the card for the first layer,
//! about 17.5 GiB for the whole model.

const std = @import("std");
const cuda = @import("cuda");
const runtime = @import("runtime");
const engine = @import("engine");
const weights = @import("weights");
const validate = @import("validate");
const options = @import("ref_options");
const harness = @import("harness_options");
const models = @import("models");

const whole_model = std.mem.eql(u8, harness.model, "inkling2_mini");
const probe = if (whole_model) models.inkling2_mini else models.inkling_first_layer;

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
    /// Which tensor of that name within the slot (names repeat).
    occurrence: u32,
    /// Reference cache slot of the visit, -1 outside layers.
    slot: i32,
    /// Index of the visit in the program.
    visit: u32,
    register: []const u8,
    offset: u64,
    bytes: u64,
};

/// Every operation that has an output register, in program order.
const taps: []const Tap = blk: {
    @setEvalBranchQuota(100_000_000);
    var list: []const Tap = &.{};
    for (layout.model_bound.visits, 0..) |entry, visit| {
        const slot: i32 = if (entry.visit.ref_slot) |ref| @intCast(ref) else if (entry.visit.layer) |idx| @intCast(idx) else -1;
        var of_visit: []const Tap = &.{};
        for (entry.visit.block.ops) |op| {
            const output = op.output orelse continue;
            // Names repeat within a slot, and slot -1 spans several blocks.
            var occurrence: u32 = 0;
            for (of_visit) |earlier| {
                if (std.mem.eql(u8, earlier.name, op.name)) occurrence += 1;
            }
            if (slot == -1) {
                for (list) |earlier| {
                    if (earlier.slot == -1 and std.mem.eql(u8, earlier.name, op.name)) occurrence += 1;
                }
            }
            const info = layout.register(output.register);
            of_visit = of_visit ++ [_]Tap{.{
                .name = op.name,
                .occurrence = occurrence,
                .slot = slot,
                .visit = visit,
                .register = output.register,
                .offset = info.offset + output.entry * info.entry_bytes,
                .bytes = info.entry_bytes,
            }};
        }
        list = list ++ of_visit;
    }
    break :blk list;
};

/// The distinct tap names, in order of first appearance.
const tap_names: []const []const u8 = blk: {
    @setEvalBranchQuota(100_000_000);
    var names: []const []const u8 = &.{};
    for (taps) |tap| {
        var known = false;
        for (names) |name| known = known or std.mem.eql(u8, name, tap.name);
        if (!known) names = names ++ [_][]const u8{tap.name};
    }
    break :blk names;
};

fn nameIndex(comptime name: []const u8) usize {
    for (tap_names, 0..) |known, idx| {
        if (std.mem.eql(u8, known, name)) return idx;
    }
    unreachable;
}

/// Index of each tap's name in `tap_names`.
const tap_name_index: [taps.len]u16 = blk: {
    @setEvalBranchQuota(100_000_000);
    var out: [taps.len]u16 = undefined;
    for (taps, &out) |tap, *slot| slot.* = nameIndex(tap.name);
    break :blk out;
};

/// The reference tensors of one position, by slot, in dump order.
const Index = struct {
    /// First tensor of each slot (-1 at index 0) among `tensors`.
    by_slot: [50]std.ArrayList(validate.dump.Tensor) = @splat(.empty),

    fn build(gpa: std.mem.Allocator, dump: *const validate.Dump, position: u32) !Index {
        var index: Index = .{};
        for (dump.manifest.tensors) |tensor| {
            if (tensor.position != position or tensor.slot < -1 or tensor.slot >= 49) continue;
            try index.by_slot[@intCast(tensor.slot + 1)].append(gpa, tensor);
        }
        return index;
    }

    fn deinit(self: *Index, gpa: std.mem.Allocator) void {
        for (&self.by_slot) |*list| list.deinit(gpa);
    }

    /// The reference tensor a tap corresponds to. When several tensors of the
    /// slot share the name (the norms of the Q, K and V inputs), the one
    /// closest to `ours`: the reference lists them in the order its graph
    /// evaluates them, which is not the order the model builds them in.
    fn find(self: *const Index, dump: *const validate.Dump, tap: Tap, ours: ?[]const f32) ?validate.dump.Tensor {
        var best: ?validate.dump.Tensor = null;
        var best_error: f64 = std.math.inf(f64);
        var seen: u32 = 0;
        for (self.by_slot[@intCast(tap.slot + 1)].items) |tensor| {
            if (!std.mem.eql(u8, tensor.baseName(), tap.name)) continue;
            defer seen += 1;
            const mine = ours orelse {
                if (seen == tap.occurrence) return tensor;
                continue;
            };
            if (!std.mem.eql(u8, tensor.dtype, "f32") or tensor.elems() != mine.len) {
                if (seen == tap.occurrence) return tensor;
                continue;
            }
            const distance = validate.metrics.diff(dump.floats(tensor), mine).rel_rms;
            if (distance < best_error) {
                best_error = distance;
                best = tensor;
            }
        }
        return best;
    }
};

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

/// Agreement of all the tensors of one name, over visits and positions.
const Agreement = struct {
    compared: u32 = 0,
    sum_rel_rms: f64 = 0,
    worst_rel_rms: f64 = 0,
    worst_cosine: f64 = 1,
    worst_position: u32 = 0,
    worst_slot: i32 = -1,
    int_differ: u64 = 0,
    int_total: u64 = 0,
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
    const scratch = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(scratch);
    try weights.arena.read(io, file, header.data_offset, layout.placements, arena, scratch);
    return arena;
}

test "against the reference: every tensor, every visit, every position; then the GPU against the CPU twin" {
    // The whole model needs 17 GiB of weights on the host: not the testing
    // allocator's bookkeeping.
    const gpa = std.heap.page_allocator;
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

    const run_gpu = harness.gpu;
    var gpu: engine.Engine(layout) = undefined;
    var context: cuda.Context = undefined;
    if (run_gpu) {
        try cuda.init();
        context = try cuda.Context.create(try cuda.Device.get(0), .{});
        errdefer release(context.destroy());
        gpu = try engine.Engine(layout).init(ptx, arena, .{ .vram_limit = vram_limit, .mega = null });
        std.debug.print("kernels loaded: JIT {d:.1} s\n", .{gpu.jit_ms / 1000.0});
    }
    defer if (run_gpu) {
        gpu.deinit();
        release(context.destroy());
    };
    std.debug.print("{s}: {d} visits, {d} ops per token, {d} MB of weights on the device, {d} reference tensors per position\n", .{
        probe.desc.name, layout.visit_count, layout.launches(.ops).len, layout.weights_bytes / 1_000_000, taps.len,
    });

    const top_k = probe.dims.top_k;
    const topk_info = comptime layout.register("moe_topk");
    var experts_only_reference: u32 = 0;
    var expert_picks: u32 = 0;
    const aligned_ref = try gpa.alloc(f32, top_k * 2 * probe.dims.d_model);
    defer gpa.free(aligned_ref);
    const aligned_ours = try gpa.alloc(f32, top_k * 2 * probe.dims.d_model);
    defer gpa.free(aligned_ours);

    var agreement: [tap_names.len]Agreement = @splat(.{});
    // Layer outputs by reference slot, to see how the distance grows with depth.
    var by_slot: [48]Agreement = @splat(.{});
    var gpu_first_diff: ?struct { position: u32, register: []const u8 } = null;
    var kl_sum: f64 = 0;
    var kl_max: f64 = 0;
    var same_top: u32 = 0;
    var logit_positions: u32 = 0;
    const device_registers = if (run_gpu) try gpa.alloc(u8, layout.registers_bytes) else &.{};
    defer if (run_gpu) gpa.free(device_registers);
    const device_state = if (run_gpu) try gpa.alloc(u8, layout.state_bytes) else &.{};
    defer if (run_gpu) gpa.free(device_state);

    for (tokens[0..@min(tokens.len, harness.positions)], 0..) |token, index| {
        const position: u32 = @intCast(index);
        const token_id: u32 = @intCast(token);
        var reference = try Index.build(gpa, &dump, position);
        defer reference.deinit(gpa);

        twin.register("tokens")[0] = @bitCast(token_id);
        var next_tap: usize = 0;
        for (0..layout.visit_count) |visit| {
            twin.runVisit(.ops, 1, visit);

            // The experts each side selected at this visit, if it routes.
            var our_topk: [top_k]u32 = undefined;
            @memcpy(std.mem.asBytes(&our_topk), twin.registers[topk_info.offset..][0..@sizeOf([top_k]u32)]);
            var ref_topk: ?[]const i32 = null;
            for (taps[next_tap..]) |tap| {
                if (tap.visit != visit) break;
                if (!std.mem.eql(u8, tap.register, "moe_topk")) continue;
                const tensor = reference.find(&dump, tap, null) orelse break;
                ref_topk = std.mem.bytesAsSlice(i32, dump.bytes(tensor));
            }
            if (ref_topk) |picks| {
                for (picks) |expert| {
                    expert_picks += 1;
                    if (std.mem.findScalar(u32, &our_topk, @intCast(expert)) == null) experts_only_reference += 1;
                }
            }

            while (next_tap < taps.len and taps[next_tap].visit == visit) : (next_tap += 1) {
                const tap = taps[next_tap];
                const seen = &agreement[tap_name_index[next_tap]];
                // Only the norms repeat within a slot.
                const whole: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(twin.registers[tap.offset..][0..tap.bytes])));
                const tensor = reference.find(&dump, tap, if (std.mem.eql(u8, tap.name, "norm")) whole else null) orelse continue;
                const ours = twin.registers[tap.offset..][0..@min(tap.bytes, tensor.bytes)];
                if (std.mem.eql(u8, tensor.dtype, "i32")) {
                    const want = std.mem.bytesAsSlice(i32, dump.bytes(tensor));
                    const have = std.mem.bytesAsSlice(i32, @as([]align(4) const u8, @alignCast(ours)));
                    for (want, have) |lhs, rhs| seen.int_differ += @intFromBool(lhs != rhs);
                    seen.int_total += want.len;
                    seen.compared += 1;
                    continue;
                }
                if (!std.mem.eql(u8, tensor.dtype, "f32") or tensor.bytes > tap.bytes) return error.UnexpectedReferenceTensor;
                const theirs = dump.floats(tensor);
                const mine = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(ours)));
                // Tensors with one row per selected expert are in routing
                // order. Two experts of nearly equal probability may come out
                // in the other order, or the last one may differ, on either
                // side: the reference's own noise is enough for that. Compare
                // expert by expert.
                const result = if (perExpert(tap.register)) per_expert: {
                    const picks = ref_topk orelse return error.UnexpectedReferenceTensor;
                    const rows = theirs.len / top_k;
                    var count: usize = 0;
                    for (picks, 0..) |expert, ref_pick| {
                        const our_pick = std.mem.findScalar(u32, &our_topk, @intCast(expert)) orelse continue;
                        @memcpy(aligned_ref[count * rows ..][0..rows], theirs[ref_pick * rows ..][0..rows]);
                        @memcpy(aligned_ours[count * rows ..][0..rows], mine[our_pick * rows ..][0..rows]);
                        count += 1;
                    }
                    break :per_expert validate.metrics.diff(aligned_ref[0 .. count * rows], aligned_ours[0 .. count * rows]);
                } else validate.metrics.diff(theirs, mine);

                seen.compared += 1;
                seen.sum_rel_rms += result.rel_rms;
                seen.worst_cosine = @min(seen.worst_cosine, result.cosine);
                if (result.rel_rms >= seen.worst_rel_rms) {
                    seen.worst_rel_rms = result.rel_rms;
                    seen.worst_position = position;
                    seen.worst_slot = tap.slot;
                }
                if (std.mem.eql(u8, tap.name, "l_out") and tap.slot >= 0 and tap.slot < 48) {
                    const depth = &by_slot[@intCast(tap.slot)];
                    depth.compared += 1;
                    depth.sum_rel_rms += result.rel_rms;
                    depth.worst_rel_rms = @max(depth.worst_rel_rms, result.rel_rms);
                    depth.worst_cosine = @min(depth.worst_cosine, result.cosine);
                }
            }
        }

        // The next-token distribution, where the model has a head.
        if (whole_model) {
            if (dump.logitsAt(position)) |want| {
                const result = validate.metrics.logitsDiff(want, twin.register("logits"));
                logit_positions += 1;
                kl_sum += result.kl_div;
                kl_max = @max(kl_max, result.kl_div);
                same_top += @intFromBool(result.sameTop());
            }
        }

        // The GPU against the CPU twin: every register and all the state.
        if (run_gpu) {
            try gpu.writeRegister("tokens", std.mem.asBytes(&token_id));
            try gpu.run(.ops);
            try cuda.memory.copyDtoH(device_registers, gpu.registers);
            try gpu.readState(device_state);
            if (gpu_first_diff == null) {
                if (std.mem.findDiff(u8, twin.registers, device_registers)) |byte| {
                    gpu_first_diff = .{ .position = position, .register = registerAt(byte) };
                } else if (std.mem.findDiff(u8, twin.state, device_state)) |_| {
                    gpu_first_diff = .{ .position = position, .register = "(state)" };
                }
            }
        }
        std.debug.print("  position {d} done\n", .{position});
    }

    // Speed of the unfused plan, for the record: these operations are the
    // definition, written to be checked, not to be fast.
    if (run_gpu and whole_model) {
        const steps = 16;
        inline for (.{ engine.Mode.ops, engine.Mode.ops_graph }) |mode| {
            // The first step of a graph captures it.
            try gpu.run(mode);
            const start = std.Io.Timestamp.now(io, .awake);
            for (0..steps) |_| try gpu.enqueue(mode);
            try gpu.wait();
            const seconds = @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1e9;
            std.debug.print("  {t}: {d:.1} ms per token, {d:.1} tok/s at context ~{d}\n", .{ mode, seconds * 1000.0 / steps, steps / seconds, (try gpu.readStep()).pos });
        }
    }

    std.debug.print("  tensor                       n   rel RMS: mean      worst (pos, slot)   min cosine\n", .{});
    for (tap_names, agreement) |name, seen| {
        if (seen.compared == 0) {
            std.debug.print("  {s:<26}   -   not in the dump\n", .{name});
            continue;
        }
        if (seen.int_total != 0) {
            std.debug.print("  {s:<26} {d:>4}   {d} of {d} in another order; {d} of {d} experts selected by the reference only\n", .{
                name, seen.compared, seen.int_differ, seen.int_total, experts_only_reference, expert_picks,
            });
            continue;
        }
        std.debug.print("  {s:<26} {d:>4}   {e:>10.2}   {e:>10.2} ({d}, {d:>2})      {d:.6}\n", .{
            name, seen.compared, seen.sum_rel_rms / @as(f64, @floatFromInt(seen.compared)), seen.worst_rel_rms, seen.worst_position, seen.worst_slot, seen.worst_cosine,
        });
    }
    if (whole_model) {
        std.debug.print("  layer outputs by reference slot (mean rel RMS, min cosine):\n", .{});
        for (by_slot, 0..) |depth, slot| {
            if (depth.compared == 0) continue;
            std.debug.print("    {d:>2}: {e:.2} {d:.4}{s}", .{ slot, depth.sum_rel_rms / @as(f64, @floatFromInt(depth.compared)), depth.worst_cosine, if (slot % 4 == 3) "\n" else "   " });
        }
        std.debug.print("\n  logits over {d} positions: KL mean {e:.3}, max {e:.3}; same top-1 on {d}\n", .{
            logit_positions, kl_sum / @as(f64, @floatFromInt(@max(logit_positions, 1))), kl_max, same_top,
        });
    }
    if (run_gpu) {
        if (gpu_first_diff) |diff| {
            std.debug.print("  GPU ops against the CPU twin: first difference at position {d} in {s}\n", .{ diff.position, diff.register });
        } else {
            std.debug.print("  GPU ops against the CPU twin: every register and the state identical\n", .{});
        }
        try testing.expect(gpu_first_diff == null);
    }

    // What "matches the reference" means (architecture.md section 12): the
    // reference's own configurations differ by a few percent per layer and by
    // a KL of 1e-3 to 1e-2 on logits.
    if (whole_model) {
        try testing.expect(same_top == logit_positions);
        try testing.expect(kl_sum / @as(f64, @floatFromInt(@max(logit_positions, 1))) < 5e-3);
    } else {
        for (agreement) |seen| {
            if (seen.int_total == 0 and seen.compared != 0) try testing.expect(seen.worst_rel_rms < 0.05 and seen.worst_cosine > 0.995);
        }
    }
    try testing.expect(experts_only_reference * 16 <= expert_picks);
}
