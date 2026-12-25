//! A model or a probe of Inkling 2 Mini on the real weights, against the
//! reference dumps: every named tensor of the reference, at every visit and
//! every position of a prompt, against the CPU twin; the logits; the fused
//! plan on the CPU twin against level 0 on the CPU twin, bit for bit; then
//! the GPU kernels against the CPU twin, bit for bit.
//!
//! `zig build test-layer` runs it on the embedding and first layer,
//! `zig build test-inkling` on the whole model (`harness_options.model`).
//! `-Dref-model-prompt=p2` picks the prompt. The CPU twin takes about 10 s
//! per token on the whole model: `-Dref-model-twin=false` runs the GPU alone
//! and checks its logits only, which is how the 2048-token prompt is run
//! (`-Dref-model-prompt=long1 -Dref-model-positions=2048`).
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

const probe = models.ByName(harness.model);
const layout = probe.layout;
const whole_model = blk: {
    for (layout.model_bound.visits) |entry| {
        for (entry.visit.block.writes) |reg| {
            if (std.mem.eql(u8, reg, "logits")) break :blk true;
        }
    }
    break :blk false;
};
const uses_ple = blk: {
    for (layout.model_bound.visits) |entry| {
        for (entry.visit.block.reads) |reg| {
            if (std.mem.eql(u8, reg, "ple_embd")) break :blk true;
        }
    }
    break :blk false;
};
/// The kernel modules of the model: PTX, or cubins when the build has `ptxas`.
const kernel_images = @import("kernel_images").images;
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

/// `-log softmax(logits)[target]`, in double precision.
fn nextTokenNll(logits: []const f32, target: usize) f64 {
    var top: f32 = logits[0];
    for (logits) |value| top = @max(top, value);
    var sum: f64 = 0;
    for (logits) |value| sum += @exp(@as(f64, value) - top);
    return @log(sum) + top - logits[target];
}

/// Steps the clock table covers when the build has one (`-Dclock=true`): the
/// last ones of the decode, as many as the kernel table of a trace.
const clock_tokens = 32;

/// Largest mean KL from the reference's logits that still counts as a match,
/// about three times what llama.cpp's own configurations are from each other
/// on the same prompt (architecture.md section 12): up to 6.8e-4 on the plain
/// prompts, 7.2e-3 on the prompt of chat tokens, 4.9e-3 at the end of the
/// 2048-token one.
const default_kl_limit: f64 = if (@hasDecl(probe, "kl_limit")) probe.kl_limit else 2e-3;
const kl_limit: f64 = if (std.mem.eql(u8, harness.prompt, "p4") or std.mem.startsWith(u8, harness.prompt, "long")) @max(default_kl_limit, 2e-2) else default_kl_limit;
const tap_rel_rms_limit: f64 = if (@hasDecl(probe, "tap_rel_rms_limit")) probe.tap_rel_rms_limit else 0.05;
const tap_cosine_limit: f64 = if (@hasDecl(probe, "tap_cosine_limit")) probe.tap_cosine_limit else 0.995;

/// Runs of consecutive positions where position arithmetic changes regime:
/// the window fills (1023) and its ring of 1025 cells wraps (1025, 2050),
/// global layers go past the reach of the relative bias (1024), the context
/// ends. Each run starts from an empty state: what is checked is that the
/// CPU twin gets through with its safety checks on and that the GPU leaves
/// the same bits, not the values.
const edge_runs: []const models.EdgeRun = if (@hasDecl(probe, "edge_runs"))
    &probe.edge_runs
else
    &.{.{ .first = probe.limits.max_ctx -| 3, .count = @min(3, probe.limits.max_ctx) }};

/// Times every launch of the plan at `level` at position `context` and
/// prints the operations by decreasing share of a token step. Each launch is
/// queued `repeats` times back to back outside a graph: the figure includes
/// about a microsecond of host time per launch and reads weights that the
/// previous repetition left in the caches. For what a kernel costs in a real
/// step, use an nsys trace (`tools/nsys_ops.py`). The state is whatever the
/// engine holds: timings, not values.
fn profilePlan(gpa: std.mem.Allocator, comptime level: runtime.Level, gpu: *engine.Engine(layout), context: u32) !void {
    const repeats = 16;
    const plan = comptime layout.launches(level);
    try gpu.seek(context);
    try gpu.run(if (level == .ops) .ops else .phases);
    try gpu.seek(context);

    const Total = struct { nanos: u64 = 0, count: u32 = 0 };
    var totals: std.array_hash_map.String(Total) = .empty;
    defer totals.deinit(gpa);
    for (plan, 0..) |launch, index| {
        const start = std.Io.Timestamp.now(io, .awake);
        try gpu.enqueueRepeated(level, index, repeats);
        try gpu.wait();
        const slot = try totals.getOrPutValue(gpa, layout.kernel_info[launch.kernel].phase, .{});
        slot.value_ptr.nanos += @intCast(start.untilNow(io, .awake).toNanoseconds());
        slot.value_ptr.count += 1;
    }
    try gpu.reset();

    totals.sort(struct {
        values: []const Total,
        /// Largest total first.
        pub fn lessThan(ctx: @This(), lhs: usize, rhs: usize) bool {
            return ctx.values[lhs].nanos > ctx.values[rhs].nanos;
        }
    }{ .values = totals.values() });
    var total: u64 = 0;
    for (totals.values()) |value| total += value.nanos;
    const step_us = @as(f64, @floatFromInt(total)) / repeats / 1000.0;
    std.debug.print("  profile of {t} at position {d}: {d} launches, {d:.1} ms per token if nothing else costs\n", .{ level, context, plan.len, step_us / 1000.0 });
    std.debug.print("  operation                               per token   us each   us per token   share   cumulated\n", .{});
    var cumulated: f64 = 0;
    for (totals.keys(), totals.values()) |name, value| {
        const micros = @as(f64, @floatFromInt(value.nanos)) / repeats / 1000.0;
        cumulated += micros;
        std.debug.print("  {s:<38} {d:>10} {d:>9.1} {d:>14.0} {d:>6.1}% {d:>10.1}%\n", .{
            name, value.count, micros / @as(f64, @floatFromInt(value.count)), micros, 100.0 * micros / step_us, 100.0 * cumulated / step_us,
        });
    }
}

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
    for ([_][]const u8{ "moe_wscaled", "moe_weights", "moe_gate_up", "moe_gate", "moe_up", "moe_hidden", "moe_down", "moe_weighted" }) |name| {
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

/// Hashes row `row` of every register of the arena `registers` into `out`.
fn hashRegisterRows(registers: []const u8, row: usize, out: []u64) void {
    inline for (layout.model_bound.model.registers, 0..) |reg, index| {
        const info = comptime layout.register(reg.name);
        out[index] = std.hash.Wyhash.hash(0, registers[info.offset + row * info.row_bytes ..][0..info.row_bytes]);
    }
}

/// Where a pass of several rows first leaves the single steps. The first
/// positions are run launch by launch, one per step, then as the rows of one
/// pass: behind each launch, every row of every register is set against
/// what the single step of that position held behind the same launch. Both
/// start from zeroed registers, since a launch may write part of a row only.
/// Prints the first launch where a row differs, with the rows and the
/// registers. Leaves the engine reset, one row per step.
fn locateRowDifference(gpa: std.mem.Allocator, gpu: anytype, comptime level: runtime.Level, pass_tokens: []const u32, registers: []u8) !void {
    const launches = comptime layout.launches(level);
    const names = comptime blk: {
        var out: [launches.len][]const u8 = undefined;
        for (launches, 0..) |launch, index| out[index] = layout.kernels[launch.kernel].name;
        break :blk out;
    };
    const visits = comptime blk: {
        var out: [launches.len]usize = undefined;
        for (launches, 0..) |launch, index| out[index] = launch.visit;
        break :blk out;
    };
    const count = layout.model_bound.model.registers.len;
    const rows = pass_tokens.len;
    const single = try gpa.alloc(u64, rows * launches.len * count);
    defer gpa.free(single);
    var now: [count]u64 = undefined;

    try gpu.setRows(1);
    try gpu.reset();
    for (0..rows) |row| {
        try gpu.clearRegisters();
        try gpu.writeRows("tokens", std.mem.sliceAsBytes(pass_tokens[row..][0..1]));
        for (0..launches.len) |index| {
            try gpu.enqueuePart(level, index, 1);
            try gpu.wait();
            try cuda.memory.copyDtoH(registers, gpu.registers);
            hashRegisterRows(registers, 0, single[(row * launches.len + index) * count ..][0..count]);
        }
    }
    try gpu.setRows(@intCast(rows));
    try gpu.reset();
    try gpu.writeRows("tokens", std.mem.sliceAsBytes(pass_tokens));
    var found = false;
    for (0..launches.len) |index| {
        try gpu.enqueuePart(level, index, 1);
        try gpu.wait();
        try cuda.memory.copyDtoH(registers, gpu.registers);
        for (0..rows) |row| {
            hashRegisterRows(registers, row, &now);
            inline for (layout.model_bound.model.registers, 0..) |reg, which| {
                if (now[which] != single[(row * launches.len + index) * count + which]) {
                    std.debug.print("  a pass of {d} rows leaves the single steps at launch {d} of {d}, {s} (visit {d}): row {d} of register {s}\n", .{
                        rows, index, launches.len, names[index], visits[index], row, reg.name,
                    });
                    found = true;
                }
            }
        }
        if (found) break;
    }
    if (!found) std.debug.print("  a pass of {d} rows: behind every launch, every register row is the one of the single step of its position\n", .{rows});
    try gpu.setRows(1);
    try gpu.reset();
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
    if (comptime models.qwen4_35b_a3b.moe_g8i8) {
        try weights.verifyCompatible(&header, probe.bound.prof.arch, layout.placements, &diag);
    } else {
        try weights.verify(&header, probe.bound.prof, &diag);
    }

    const arena = try gpa.alignedAlloc(u8, .fromByteUnits(runtime.layout.buffer_align), layout.weights_bytes);
    errdefer gpa.free(arena);
    @memset(arena, 0);
    const file = try std.Io.Dir.cwd().openFile(io, options.model_path, .{});
    defer file.close(io);
    const scratch = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(scratch);
    if (comptime models.qwen4_35b_a3b.moe_g8i8) {
        try weights.arena.readFromHeader(io, file, &header, layout.placements, arena, scratch);
    } else {
        try weights.arena.read(io, file, header.data_offset, layout.placements, arena, scratch);
    }
    return arena;
}

const PleSource = struct {
    cfg: weights.ple.Config,
    table: weights.ple.Table,
    rows: [weights.ple.max_heads]u32 = @splat(0),
    values: []f32,

    fn open(gpa: std.mem.Allocator, model_path: []const u8) !PleSource {
        var diag: weights.gguf.Diagnostic = .{};
        var header = try weights.gguf.parseFile(gpa, io, .cwd(), model_path, &diag);
        defer header.deinit();
        const cfg = try weights.ple.Config.fromHeader(&header);

        const suffix = "-00001-of-00002.gguf";
        if (!std.mem.endsWith(u8, model_path, suffix)) return error.InvalidPleShardPath;
        const prefix = model_path[0 .. model_path.len - suffix.len];
        const shard2 = try std.mem.concat(gpa, u8, &.{ prefix, "-00002-of-00002.gguf" });
        defer gpa.free(shard2);

        const table = try weights.ple.Table.open(gpa, io, .cwd(), shard2, "per_layer_token_embd.weight");
        const values = try gpa.alloc(f32, cfg.totalWidth());
        return .{ .cfg = cfg, .table = table, .values = values };
    }

    fn deinit(self: *PleSource, gpa: std.mem.Allocator) void {
        self.table.close(io);
        gpa.free(self.values);
    }

    fn gather(self: *PleSource, token_ids: []const u32, pos: usize) ![]const f32 {
        const heads = self.cfg.headCount();
        self.cfg.hashRows(token_ids, pos, self.rows[0..heads]);
        try self.table.gather(io, self.rows[0..heads], self.values);
        return self.values;
    }
};

test "against the reference: every tensor, every visit, every position; then the GPU against the CPU twin" {
    // The whole model needs 17 GiB of weights on the host: not the testing
    // allocator's bookkeeping.
    const gpa = std.heap.page_allocator;
    const arena = try loadArena(gpa) orelse return error.SkipZigTest;
    defer gpa.free(arena);
    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, harness.ref_kind, harness.prompt });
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
    const token_ids = try gpa.alloc(u32, tokens.len);
    defer gpa.free(token_ids);
    for (tokens, token_ids) |tok, *dst| dst.* = @intCast(tok);

    var ple_source: ?PleSource = if (uses_ple) try PleSource.open(gpa, options.model_path) else null;
    defer if (ple_source) |*source| source.deinit(gpa);

    const run_gpu = harness.gpu;
    const run_twin = harness.twin;
    if (!run_twin and !(run_gpu and whole_model)) return error.NothingToRun;
    const twin = if (run_twin) try runtime.cpu.Engine(layout).create(gpa, arena) else undefined;
    defer if (run_twin) twin.destroy();
    // A second twin runs the fused plan: the hand-fused phases are host code
    // too, and must leave the state and the output level 0 leaves.
    const fused_twin = if (run_twin) try runtime.cpu.Engine(layout).create(gpa, arena) else undefined;
    defer if (run_twin) fused_twin.destroy();

    var gpu: engine.Engine(layout) = undefined;
    var context: cuda.Context = undefined;
    if (run_gpu) {
        try cuda.init();
        context = try cuda.Context.create(try cuda.Device.get(0), .{});
        errdefer release(context.destroy());
        const sms: u32 = @intCast(try (try cuda.Device.get(0)).attribute(.multiprocessor_count));
        gpu = try engine.Engine(layout).init(kernel_images, arena, .{ .vram_limit = vram_limit, .mega = null, .sequence = .{ .workers = sms, .lanes = harness.sequence_lanes } });
        std.debug.print("kernels loaded: JIT {d:.1} s\n", .{gpu.jit_ms / 1000.0});
    }
    defer if (run_gpu) {
        gpu.deinit();
        release(context.destroy());
    };
    std.debug.print("{s}, prompt {s}: {d} visits, {d} ops per token, {d} MB of weights on the device, {d} reference tensors per position\n", .{
        probe.desc.name, harness.prompt, layout.visit_count, layout.launches(.ops).len, layout.weights_bytes / 1_000_000, taps.len,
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
    var fused_first_diff: ?struct { position: u32, what: []const u8 } = null;
    var nll_sum: f64 = 0;
    var nll_count: u32 = 0;
    var kl_sum: f64 = 0;
    var kl_max: f64 = 0;
    var same_top: u32 = 0;
    var logit_positions: u32 = 0;
    // Smallest probability the reference gives its own choice where the two
    // sides choose differently: a near-tie is noise, a confident one is not.
    var top_flips_max_prob: f64 = 0;
    const device_logits = if (run_gpu and whole_model) try gpa.alloc(f32, (comptime layout.register("logits")).row_bytes / @sizeOf(f32)) else &.{};
    defer if (run_gpu and whole_model) gpa.free(device_logits);
    // Fingerprint of what the run computed: the output of every position,
    // then the state. Two builds that print the same one computed
    // the same bits; it is how a faster kernel is shown to change nothing.
    var output_hash: std.hash.Wyhash = .init(0);
    var decode_start: std.Io.Timestamp = undefined;
    var decode_tokens: u32 = 0;
    // The decode's wall time from inside: after the first step (it captures
    // the graph), and over the last `clock_tokens` steps, where the context
    // is at its longest and which is what a trace or the clock table shows.
    var steady_start: std.Io.Timestamp = undefined;
    var tail_start: std.Io.Timestamp = undefined;
    var decode_end: std.Io.Timestamp = undefined;
    var launch_ns: u64 = 0;
    var wait_ns: u64 = 0;
    var steady_ms: f64 = 0;
    var tail_ms: f64 = 0;
    // With several rows per step asked for: what each position's logits
    // hash to in single steps, to set the rows of a pass against.
    const single_hashes = if (harness.rows > 1) try gpa.alloc(u64, @min(tokens.len, harness.positions)) else &.{};
    defer if (harness.rows > 1) gpa.free(single_hashes);
    const device_registers = if (run_gpu) try gpa.alloc(u8, layout.registers_bytes) else &.{};
    defer if (run_gpu) gpa.free(device_registers);
    const device_state = if (run_gpu) try gpa.alloc(u8, layout.state_bytes) else &.{};
    defer if (run_gpu) gpa.free(device_state);

    for (tokens[0..@min(tokens.len, harness.positions)], 0..) |token, index| {
        const position: u32 = @intCast(index);
        const token_id: u32 = @intCast(token);
        const ple_values: []const f32 = if (ple_source) |*source| try source.gather(token_ids, position) else &.{};
        if (!run_twin) {
            // The GPU alone, as one CUDA graph per token: its logits against
            // the reference wherever the dump has them.
            // Timed as a decode: the token goes up, the step runs, the logits
            // come back to the host at every position, as a sampler needs.
            if (position == 0) decode_start = std.Io.Timestamp.now(io, .awake);
            if (position == 1) steady_start = std.Io.Timestamp.now(io, .awake);
            if (position + clock_tokens == @min(tokens.len, harness.positions)) tail_start = std.Io.Timestamp.now(io, .awake);
            // With the clock table: the last `clock_tokens` steps, like a trace.
            if (runtime.abi.clock.enabled and position + clock_tokens == @min(tokens.len, harness.positions)) try gpu.resetClock();
            try gpu.writeRegister("tokens", std.mem.asBytes(&token_id));
            if (uses_ple) try gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(ple_values));
            // Where a token's wall time goes on the host: the call that
            // queues the step (the card does nothing until it returns), then
            // the wait for the step and the copy of the logits.
            const before_launch = std.Io.Timestamp.now(io, .awake);
            try gpu.enqueue(if (harness.fused) .phases_graph else .ops_graph);
            const after_launch = std.Io.Timestamp.now(io, .awake);
            try gpu.readRegister("logits", device_logits);
            if (position != 0) {
                launch_ns += @intCast(before_launch.durationTo(after_launch).toNanoseconds());
                wait_ns += @intCast(after_launch.untilNow(io, .awake).toNanoseconds());
            }
            decode_end = std.Io.Timestamp.now(io, .awake);
            decode_tokens += 1;
            if (dump.logitsAt(position)) |want| {
                const result = validate.metrics.logitsDiff(want, device_logits);
                logit_positions += 1;
                kl_sum += result.kl_div;
                kl_max = @max(kl_max, result.kl_div);
                same_top += @intFromBool(result.sameTop());
                if (!result.sameTop()) top_flips_max_prob = @max(top_flips_max_prob, result.ref_top_prob);
                if (harness.trace) std.debug.print("  kl {d} {e:.3} {s}\n", .{ position, result.kl_div, if (result.sameTop()) "same" else "other" });
            }
            // What the engine gives the token that does come next. The
            // log-sum-exp of 200 000 logits is host time inside the timed
            // decode: an option, off when the decode is being timed.
            if (harness.nll and index + 1 < tokens.len) {
                const value = nextTokenNll(device_logits, @intCast(tokens[index + 1]));
                nll_sum += value;
                nll_count += 1;
                std.debug.print("  nll {d} {d:.6}\n", .{ position, value });
            }
            // Every position, not only those the dump has logits for: on a
            // long prompt it has none, and the fingerprint hashed nothing.
            output_hash.update(std.mem.sliceAsBytes(device_logits));
            if (harness.rows > 1) single_hashes[position] = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(device_logits));
            if (position % 256 == 255) std.debug.print("  position {d} done\n", .{position});
            continue;
        }
        var reference = try Index.build(gpa, &dump, position);
        defer reference.deinit(gpa);

        twin.register("tokens")[0] = @bitCast(token_id);
        if (uses_ple) @memcpy(twin.register("ple_embd"), ple_values);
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
                if ((std.mem.eql(u8, tap.name, "l_out") or std.mem.eql(u8, tap.name, "l_last")) and tap.slot >= 0 and tap.slot < 48) {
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
                if (!result.sameTop()) top_flips_max_prob = @max(top_flips_max_prob, result.ref_top_prob);
            }
        }

        output_hash.update(std.mem.sliceAsBytes(twin.register(if (whole_model) "logits" else "cur")));

        // The fused plan on the host against level 0 on the host. Its
        // intermediate registers are not level 0's: the output and the state.
        fused_twin.register("tokens")[0] = @bitCast(token_id);
        if (uses_ple) @memcpy(fused_twin.register("ple_embd"), ple_values);
        fused_twin.run(.phases, 1);
        if (fused_first_diff == null) {
            const output = if (whole_model) "logits" else "cur";
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(twin.register(output)), std.mem.sliceAsBytes(fused_twin.register(output)))) {
                fused_first_diff = .{ .position = position, .what = output };
            } else if (std.mem.findDiff(u8, twin.state, fused_twin.state)) |_| {
                fused_first_diff = .{ .position = position, .what = "the state" };
            }
        }

        // The GPU against the CPU twin: every register and all the state.
        if (run_gpu) {
            try gpu.writeRegister("tokens", std.mem.asBytes(&token_id));
            if (uses_ple) try gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(ple_values));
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

    // The timed loop queues a step and reads its logits back: it never asks
    // whether a grid barrier gave up, after which every kernel returns at
    // once and the logits are whatever was there. Ask once, behind it.
    if (decode_tokens != 0 and (try gpu.readStep()).abort != 0) return error.KernelGaveUp;

    if (decode_tokens > 1) {
        // The first step captures the graph; it is in the total.
        const seconds = @as(f64, @floatFromInt(decode_start.untilNow(io, .awake).toNanoseconds())) / 1e9;
        std.debug.print("  decode of the prompt: {d} tokens in {d:.2} s, {d:.2} ms per token, {d:.1} tok/s (logits read at every token)\n", .{
            decode_tokens, seconds, seconds * 1000.0 / @as(f64, @floatFromInt(decode_tokens)), @as(f64, @floatFromInt(decode_tokens)) / seconds,
        });
        if (decode_tokens > 2 * clock_tokens) {
            const steady: f64 = @floatFromInt(decode_tokens - 1);
            const steady_us = @as(f64, @floatFromInt(steady_start.durationTo(decode_end).toNanoseconds())) / 1e3 / steady;
            const tail_us = @as(f64, @floatFromInt(tail_start.durationTo(decode_end).toNanoseconds())) / 1e3 / clock_tokens;
            const launch_us = @as(f64, @floatFromInt(launch_ns)) / 1e3 / steady;
            const wait_us = @as(f64, @floatFromInt(wait_ns)) / 1e3 / steady;
            steady_ms = steady_us / 1e3;
            tail_ms = tail_us / 1e3;
            std.debug.print("  after the first step: {d:.3} ms per token; the last {d} tokens: {d:.3} ms per token\n", .{
                steady_us / 1e3, clock_tokens, tail_us / 1e3,
            });
            std.debug.print("  per token on the host: {d:.0} us to queue the step, {d:.0} us waiting for it and copying the logits, {d:.0} us of anything else\n", .{
                launch_us, wait_us, @max(0.0, steady_us - launch_us - wait_us),
            });
        }
        if (runtime.abi.clock.enabled and run_gpu and !run_twin) try gpu.printClock();
        if (nll_count != 0) {
            const mean = nll_sum / @as(f64, @floatFromInt(nll_count));
            std.debug.print("  perplexity over {d} positions: {d:.4} (mean NLL {d:.6})\n", .{ nll_count, @exp(mean), mean });
        }
    }

    const state_hash = if (run_twin) std.hash.Wyhash.hash(0, twin.state) else blk: {
        try gpu.readState(device_state);
        break :blk std.hash.Wyhash.hash(0, device_state);
    };
    std.debug.print("  fingerprint: outputs {x:0>16}, state {x:0>16}\n", .{ output_hash.final(), state_hash });

    // Several rows per step: the same tokens again from an empty state,
    // `rows` at a time, each row reading the rows before it in its pass.
    // Row by row the logits must be the bits of the single steps, and so
    // must the state behind the last pass. Timed the same way as the decode.
    if (harness.rows > 1 and run_gpu and !run_twin) {
        comptime if (harness.rows > layout.sized_for.max_rows) @compileError("the model is built for fewer rows per step: add -Dmax-rows");
        const rows: u32 = harness.rows;
        const passes = decode_tokens / rows;
        const tail_passes: u32 = @max(1, clock_tokens / rows);
        const vocab = device_logits.len;
        const pass_logits = try gpa.alloc(f32, rows * vocab);
        defer gpa.free(pass_logits);
        const ple_width: usize = if (uses_ple) (comptime layout.register("ple_embd")).row_bytes / @sizeOf(f32) else 0;
        const pass_ple = if (uses_ple) try gpa.alloc(f32, rows * ple_width) else &.{};
        defer if (uses_ple) gpa.free(pass_ple);
        var pass_tokens: [harness.rows]u32 = undefined;
        var differing: u32 = 0;
        var first_differing: u32 = 0;
        var pass_steady: std.Io.Timestamp = undefined;
        var pass_tail: std.Io.Timestamp = undefined;
        var pass_end: std.Io.Timestamp = undefined;
        try gpu.reset();
        try gpu.setRows(rows);
        for (0..passes) |pass| {
            for (&pass_tokens, 0..) |*slot, row| slot.* = @intCast(tokens[pass * rows + row]);
            if (ple_source) |*source| {
                for (0..rows) |row| {
                    const row_ple = try source.gather(token_ids, @intCast(pass * rows + row));
                    @memcpy(pass_ple[row * ple_width ..][0..ple_width], row_ple);
                }
            }
            if (pass == 1) pass_steady = std.Io.Timestamp.now(io, .awake);
            if (pass + tail_passes == passes) pass_tail = std.Io.Timestamp.now(io, .awake);
            try gpu.writeRows("tokens", std.mem.sliceAsBytes(&pass_tokens));
            if (uses_ple) try gpu.writeRows("ple_embd", std.mem.sliceAsBytes(pass_ple));
            try gpu.enqueue(if (harness.fused) .phases_graph else .ops_graph);
            try gpu.readRows("logits", pass_logits);
            for (0..rows) |row| {
                const position: u32 = @intCast(pass * rows + row);
                if (std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(pass_logits[row * vocab ..][0..vocab])) != single_hashes[position]) {
                    if (differing == 0) first_differing = position;
                    differing += 1;
                }
            }
            pass_end = std.Io.Timestamp.now(io, .awake);
        }
        if ((try gpu.readStep()).abort != 0) return error.KernelGaveUp;
        try gpu.readState(device_state);
        // Only when the passes stop where the single steps did.
        const state_compared = passes * rows == decode_tokens;
        const state_same = std.hash.Wyhash.hash(0, device_state) == state_hash;
        if (differing == 0) {
            std.debug.print("  {d} rows per step, {d} passes: the logits of {d} positions are the bits of the single steps", .{ rows, passes, passes * rows });
        } else {
            std.debug.print("  {d} rows per step, {d} passes: THE LOGITS OF {d} POSITIONS OF {d} DIFFER from the single steps, first at position {d}", .{ rows, passes, differing, passes * rows, first_differing });
        }
        std.debug.print("; the state {s}\n", .{if (!state_compared) "not compared (the passes stop earlier)" else if (state_same) "identical" else "DIFFERS"});
        if (passes > 2 * tail_passes and steady_ms != 0) {
            const pass_ms = @as(f64, @floatFromInt(pass_steady.durationTo(pass_end).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(passes - 1));
            const pass_tail_ms = @as(f64, @floatFromInt(pass_tail.durationTo(pass_end).toNanoseconds())) / 1e6 / @as(f64, @floatFromInt(tail_passes));
            std.debug.print("  a pass of {d} rows: {d:.3} ms after the first pass, {d:.2} single tokens; the last {d} passes: {d:.3} ms, {d:.2} single tokens\n", .{
                rows, pass_ms, pass_ms / steady_ms, tail_passes, pass_tail_ms, pass_tail_ms / tail_ms,
            });
        }
        // The transaction of speculative decoding with stand-in drafts: a
        // pass is one sure row and `rows - 1` drafts, each the token that
        // does come next with a given probability and another one
        // otherwise. The rows up to the first wrong draft are kept, the
        // next pass starts behind them and writes over what the others
        // left. Whatever the drafts, the kept logits must be the bits of
        // the single steps: nothing a wrong row wrote may be read again.
        var drafts_differ = false;
        if (harness.drafts and differing == 0) {
            const count: u32 = decode_tokens;
            for ([_]u32{ 100, 68, 50, 0 }) |right_percent| {
                var prng: std.Random.DefaultPrng = .init(0x5eed_0000 + right_percent);
                const random = prng.random();
                try gpu.reset();
                try gpu.setRows(rows);
                var pos: u32 = 0;
                var pass_count: u32 = 0;
                var wrong_logits: u32 = 0;
                var first_wrong: u32 = 0;
                var kept_after_first: u32 = 0;
                var spec_steady: std.Io.Timestamp = undefined;
                var spec_end: std.Io.Timestamp = undefined;
                while (pos < count) : (pass_count += 1) {
                    if (pass_count == 1) {
                        spec_steady = std.Io.Timestamp.now(io, .awake);
                        kept_after_first = pos;
                    }
                    // Row 0 is sure; each draft is right or not, and a wrong
                    // one is another valid token. Past the prompt: wrong.
                    pass_tokens[0] = @intCast(tokens[pos]);
                    var right: u32 = 0;
                    var all_right = true;
                    for (1..rows) |row| {
                        const draft_pos = pos + @as(u32, @intCast(row));
                        const good = draft_pos < count and random.uintLessThan(u32, 100) < right_percent;
                        const truth: u32 = if (draft_pos < count) @intCast(tokens[draft_pos]) else 0;
                        pass_tokens[row] = if (good) truth else (truth + 1) % @as(u32, @intCast(vocab));
                        all_right = all_right and good;
                        if (all_right) right += 1;
                    }
                    if (ple_source) |*source| {
                        // PLE n-grams look back at most 2 tokens (`ngram_size = 3`):
                        // build a tiny local window `[pos-2, pos-1, pass_tokens[0..rows]]`.
                        var win: [2 + harness.rows]u32 = undefined;
                        var win_len: usize = 0;
                        const prefix_start: usize = if (pos >= 2) pos - 2 else 0;
                        for (prefix_start..pos) |p| {
                            win[win_len] = token_ids[p];
                            win_len += 1;
                        }
                        const pass_base = win_len;
                        for (pass_tokens) |tok| {
                            win[win_len] = tok;
                            win_len += 1;
                        }
                        for (0..rows) |row| {
                            const row_ple = try source.gather(win[0..win_len], @intCast(pass_base + row));
                            @memcpy(pass_ple[row * ple_width ..][0..ple_width], row_ple);
                        }
                    }
                    try gpu.writeRows("tokens", std.mem.sliceAsBytes(&pass_tokens));
                    if (uses_ple) try gpu.writeRows("ple_embd", std.mem.sliceAsBytes(pass_ple));
                    try gpu.enqueue(if (harness.fused) .phases_graph else .ops_graph);
                    try gpu.readRows("logits", pass_logits);
                    for (0..right + 1) |row| {
                        const position = pos + @as(u32, @intCast(row));
                        if (std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(pass_logits[row * vocab ..][0..vocab])) != single_hashes[position]) {
                            if (wrong_logits == 0) first_wrong = position;
                            wrong_logits += 1;
                        }
                    }
                    pos += right + 1;
                    try gpu.setPosition(pos);
                    spec_end = std.Io.Timestamp.now(io, .awake);
                }
                if ((try gpu.readStep()).abort != 0) return error.KernelGaveUp;
                const kept: f64 = @floatFromInt(count - kept_after_first);
                const spec_ms = @as(f64, @floatFromInt(spec_steady.durationTo(spec_end).toNanoseconds())) / 1e6;
                std.debug.print("  drafts right {d} % of the time, {d} rows a pass: {d} tokens in {d} passes ({d:.2} a pass)", .{
                    right_percent, rows, count, pass_count, @as(f64, @floatFromInt(count)) / @as(f64, @floatFromInt(pass_count)),
                });
                if (wrong_logits == 0) {
                    std.debug.print(", every kept row the bits of its single step", .{});
                } else {
                    std.debug.print(", THE LOGITS OF {d} KEPT ROWS DIFFER, first at position {d}", .{ wrong_logits, first_wrong });
                    drafts_differ = true;
                }
                if (pass_count > 1 and steady_ms != 0) {
                    std.debug.print("; {d:.3} ms a pass, {d:.3} ms a kept token, {d:.1} tok/s, {d:.2} times the single steps\n", .{
                        spec_ms / @as(f64, @floatFromInt(pass_count - 1)), spec_ms / kept, kept * 1e3 / spec_ms, steady_ms * kept / spec_ms,
                    });
                } else std.debug.print("\n", .{});
            }
        }
        try gpu.setRows(1);
        try gpu.reset();
        if (drafts_differ) return error.DraftsDiffer;
        if (differing != 0) {
            for (&pass_tokens, 0..) |*slot, row| slot.* = @intCast(tokens[row]);
            try locateRowDifference(gpa, &gpu, if (harness.fused) .phases else .ops, &pass_tokens, device_registers);
        }
        if (differing != 0 or (state_compared and !state_same)) return error.RowsDiffer;
    }

    if (harness.edges and run_twin) {
        const token_id: u32 = @intCast(tokens[0]);
        const edge_ple: []const f32 = if (ple_source) |*source| try source.gather(token_ids, 0) else &.{};
        for (edge_runs) |edge| {
            twin.reset();
            twin.step.pos = edge.first;
            if (run_gpu) {
                try gpu.reset();
                try gpu.seek(edge.first);
            }
            for (0..edge.count) |offset| {
                const position: u32 = edge.first + @as(u32, @intCast(offset));
                twin.register("tokens")[0] = @bitCast(token_id);
                if (uses_ple) @memcpy(twin.register("ple_embd"), edge_ple);
                twin.run(.ops, 1);
                if (run_gpu) {
                    try gpu.writeRegister("tokens", std.mem.asBytes(&token_id));
                    if (uses_ple) try gpu.writeRegister("ple_embd", std.mem.sliceAsBytes(edge_ple));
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
                std.debug.print("  edge position {d} done\n", .{position});
            }
        }
        if (run_gpu) try gpu.reset();
    }

    // Without the twin: the fused plan against level 0, both on the GPU, at
    // the same edges. A prompt does not reach them, and the fused phases have
    // code of their own for what happens there (chunks of keys, the ring).
    if (harness.edges and !run_twin and run_gpu and whole_model) {
        const token_id: u32 = @intCast(tokens[0]);
        for (edge_runs) |edge| {
            var hashes: [2]u64 = undefined;
            inline for (.{ engine.Mode.ops_graph, engine.Mode.phases_graph }, &hashes) |mode, *hash| {
                try gpu.reset();
                try gpu.seek(edge.first);
                var hasher: std.hash.Wyhash = .init(0);
                for (0..edge.count) |_| {
                    try gpu.writeRegister("tokens", std.mem.asBytes(&token_id));
                    try gpu.run(mode);
                    try gpu.readRegister("logits", device_logits);
                    hasher.update(std.mem.sliceAsBytes(device_logits));
                }
                try gpu.readState(device_state);
                hasher.update(device_state);
                hash.* = hasher.final();
            }
            std.debug.print("  edge positions {d} to {d}: fused plan {s} level 0 ({x:0>16})\n", .{
                edge.first, edge.first + edge.count - 1, if (hashes[0] == hashes[1]) "same bits as" else "DIFFERS from", hashes[1],
            });
            try testing.expectEqual(hashes[0], hashes[1]);
        }
        try gpu.reset();
    }

    // Speed of the unfused plan, for the record: these operations are the
    // definition, written to be checked, not to be fast.
    if (run_gpu and whole_model) {
        const steps = 16;
        std.debug.print("  fused plan: {d} launches per token, {d} stages in sequences of {d} x {d} threads\n", .{
            layout.launches(.phases).len, layout.barriers_per_step, gpu.sequence.workers, gpu.sequence.lanes,
        });
        inline for (.{ engine.Mode.ops, engine.Mode.ops_graph, engine.Mode.phases, engine.Mode.phases_graph }) |mode| {
            // The first step of a graph captures it.
            try gpu.run(mode);
            const start = std.Io.Timestamp.now(io, .awake);
            for (0..steps) |_| try gpu.enqueue(mode);
            try gpu.wait();
            const seconds = @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1e9;
            std.debug.print("  {t}: {d:.1} ms per token, {d:.1} tok/s at context ~{d}\n", .{ mode, seconds * 1000.0 / steps, steps / seconds, (try gpu.readStep()).pos });
        }
    }

    // The sequence kernels on other grids: the graph is captured again.
    if (run_gpu and whole_model and harness.fused) {
        const steps = 16;
        const sms = gpu.sequence.workers;
        inline for (.{ .{ 1, 512 }, .{ 8, 256 }, .{ 41, 64 }, .{ 82, 64 }, .{ 82, 128 }, .{ 0, harness.sequence_lanes } }) |grid| {
            try gpu.setSequenceGrid(.{ .workers = if (grid[0] == 0) sms else grid[0], .lanes = grid[1] });
            // A sequence with many registers per thread cannot be launched
            // on large CTAs: say so and go on.
            if (gpu.run(.phases_graph)) |_| {
                const start = std.Io.Timestamp.now(io, .awake);
                for (0..steps) |_| try gpu.enqueue(.phases_graph);
                try gpu.wait();
                const seconds = @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1e9;
                std.debug.print("  phases_graph, sequences of {d} x {d}: {d:.1} ms per token\n", .{ gpu.sequence.workers, grid[1], seconds * 1000.0 / steps });
            } else |err| switch (err) {
                error.LaunchOutOfResources => std.debug.print("  phases_graph, sequences of {d} x {d}: cannot be launched (registers per thread)\n", .{ gpu.sequence.workers, grid[1] }),
                else => return err,
            }
        }
    }

    if (run_gpu and whole_model and harness.profile) {
        if (harness.fused) try profilePlan(gpa, .phases, &gpu, harness.profile_context) else try profilePlan(gpa, .ops, &gpu, harness.profile_context);
    }

    if (run_twin) std.debug.print("  tensor                       n   rel RMS: mean      worst (pos, slot)   min cosine\n", .{});
    for (tap_names, agreement) |name, seen| {
        if (!run_twin) break;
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
        if (run_twin) std.debug.print("  layer outputs by reference slot (mean rel RMS, min cosine):\n", .{});
        for (by_slot, 0..) |depth, slot| {
            if (depth.compared == 0) continue;
            std.debug.print("    {d:>2}: {e:.2} {d:.4}{s}", .{ slot, depth.sum_rel_rms / @as(f64, @floatFromInt(depth.compared)), depth.worst_cosine, if (slot % 4 == 3) "\n" else "   " });
        }
        std.debug.print("\n  logits over {d} positions: KL mean {e:.3}, max {e:.3}; same top-1 on {d}", .{
            logit_positions, kl_sum / @as(f64, @floatFromInt(@max(logit_positions, 1))), kl_max, same_top,
        });
        if (same_top != logit_positions) std.debug.print(" (reference at most {d:.3} sure of its choice where they differ)", .{top_flips_max_prob});
        std.debug.print("\n", .{});
    }
    if (run_twin) {
        if (fused_first_diff) |diff| {
            std.debug.print("  CPU twin, fused plan against level 0: first difference at position {d} in {s}\n", .{ diff.position, diff.what });
        } else {
            std.debug.print("  CPU twin, fused plan against level 0: the output and the state identical\n", .{});
        }
        try testing.expect(fused_first_diff == null);
    }
    if (run_gpu and run_twin) {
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
        try testing.expect(kl_sum / @as(f64, @floatFromInt(@max(logit_positions, 1))) < kl_limit);
    } else {
        for (agreement) |seen| {
            if (seen.int_total == 0 and seen.compared != 0) try testing.expect(seen.worst_rel_rms < tap_rel_rms_limit and seen.worst_cosine > tap_cosine_limit);
        }
    }
    try testing.expect(experts_only_reference * 16 <= expert_picks);
}
