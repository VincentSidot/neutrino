//! neutrino command line. Sub-commands arrive with the roadmap steps.

const std = @import("std");
const neutrino = @import("neutrino");
const build_options = @import("build_options");

const model = neutrino.model;
const quant = neutrino.quant;
const target = neutrino.models.ByName(build_options.target_model);

/// Memory bandwidth of the RTX 3090 in bytes per second (AGENTS.md).
const bandwidth = 936e9;

/// VRAM limit for the whole card, in GiB (AGENTS.md, Machine safety).
const vram_limit_gib = 22.0;
/// VRAM not ours, in bytes: desktop (1.45 GiB) and CUDA context (0.26 GiB),
/// both measured on 2026-11-22. The desktop share varies; a report, not a guard.
const held_by_others = 1.71 * 1024.0 * 1024.0 * 1024.0;

const cuda = neutrino.cuda;
const bench = neutrino.bench;

const validate = neutrino.validate;

const Error = error{ OutOfMemory, Unexpected, WriteFailed, VramBudgetExceeded } || bench.Error || validate.dump.OpenError;

/// Entry point.
pub fn main(init: std.process.Init) Error!void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var buffer: [4096]u8 = undefined;
    var file_writer: std.Io.File.Writer = .init(.stdout(), init.io, &buffer);
    const out = &file_writer.interface;

    if (args.len == 2 and std.mem.eql(u8, args[1], "budget")) {
        try budgetReport(out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "measure")) {
        try measure(init.io, out);
    } else if (args.len == 4 and std.mem.eql(u8, args[1], "compare")) {
        try compareDumps(init.gpa, init.io, out, args[2], args[3]);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "kernels")) {
        try kernelList(out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "models")) {
        try out.print("selected target: {s}\navailable targets:", .{build_options.target_model});
        inline for (neutrino.models.target_names) |name| try out.print(" {s}", .{name});
        try out.writeAll("\nbuild with -Dtarget-model=<name> to switch\n");
    } else {
        try out.writeAll("usage: neutrino budget | measure | kernels | models | compare <reference dump dir> <other dump dir>\n");
    }
    try out.flush();
}

/// Prints the kernels of the selected model: exported symbol, operation,
/// geometry. It is the way from an operation of a profile to its SASS
/// (`zig build sass`, then the symbol in `zig-out/kernels_<model>*.sass`).
fn kernelList(out: *std.Io.Writer) std.Io.Writer.Error!void {
    @setEvalBranchQuota(10_000_000);
    try out.writeAll("symbol                      variant  operation                    lanes  width  scratch\n");
    inline for (target.layout.kernels) |kernel| {
        try out.print("{s:<28} {d:>6}  {s:<28} {d:>5} {d:>6} {d:>8}\n", .{
            kernel.name, kernel.variant, kernel.phase.name, kernel.phase.lanes, kernel.phase.width, kernel.phase.scratch_bytes,
        });
    }
}

/// Prints what the bound model costs: VRAM for worst cases, and bytes read per
/// token with the decode ceiling they imply. Everything is a comptime constant.
fn budgetReport(out: *std.Io.Writer) std.Io.Writer.Error!void {
    const bound = target.bound;
    const gib = 1024.0 * 1024.0 * 1024.0;

    try out.print("{s} on {s}\n", .{ target.desc.name, target.profile.file });
    try out.print("  {d} visits, {d} code variants, weights {d:.2} GiB in the file, {d:.2} GiB on the device\n\n", .{
        bound.visits.len, bound.variant_count, asFloat(bound.weight_bytes) / gib, asFloat(bound.arena_bytes) / gib,
    });

    try out.writeAll("  VRAM (8 rows, f16 KV)\n");
    inline for (.{ 8192, 21_000, 84_000, 131_072 }) |ctx| {
        const need = comptime model.budget.vram(bound, .{ .max_ctx = ctx, .max_rows = 8 });
        try out.print("    max context {d:>6}: state {d:>5.2} GiB, total {d:>5.2} GiB\n", .{
            ctx, asFloat(need.state) / gib, asFloat(need.total()) / gib,
        });
    }

    try out.print("\n  Read per token (1 row, f16 KV), ceiling at {d:.0} GB/s\n", .{bandwidth / 1e9});
    inline for (.{ 1, 1024, 21_000, 84_000 }) |ctx| {
        const read = comptime model.budget.traffic(bound, ctx, .f16);
        try out.print("    context {d:>5}: {d:.3} GB (weights {d:.3}, KV {d:.3}) -> {d:.0} tok/s\n", .{
            ctx,
            asFloat(read.total()) / 1e9,
            asFloat(read.weightTotal()) / 1e9,
            asFloat(read.kv_cache) / 1e9,
            read.ceiling(bandwidth),
        });
    }

    // Long contexts are bounded by the global KV slots, so by their format.
    // Card total = ours + what the desktop and the CUDA context hold.
    try out.print("\n  Long context by KV format (1 row; card = ours + {d:.2} GiB held by others)\n", .{held_by_others / gib});
    inline for (.{ quant.Format.f16, quant.Format.q8_0 }) |kv_format| {
        inline for (.{ 131_072, 262_144 }) |ctx| {
            const need = comptime model.budget.vram(bound, .{ .max_ctx = ctx, .kv_format = kv_format });
            const read = comptime model.budget.traffic(bound, ctx, kv_format);
            const card = (asFloat(need.total()) + held_by_others) / gib;
            try out.print("    {s:<5} context {d:>6}: card {d:>5.2} GiB {s}, {d:.2} GB/token -> {d:.0} tok/s\n", .{
                @tagName(kv_format),                                     ctx,                         card,
                if (card <= vram_limit_gib) "(fits)  " else "(too big)", asFloat(read.total()) / 1e9, read.ceiling(bandwidth),
            });
        }
    }

    try out.writeAll("\n  Weights read per token, by format\n");
    const read = comptime model.budget.traffic(bound, 1024, .f16);
    inline for (comptime std.enums.values(quant.Format)) |format| {
        const bytes = read.weights.get(format);
        if (bytes != 0) try out.print("    {s:<7} {d:>7.1} MB  {d:>4.1} %\n", .{
            @tagName(format), asFloat(bytes) / 1e6, 100.0 * asFloat(bytes) / asFloat(read.weightTotal()),
        });
    }
}

fn asFloat(value: u64) f64 {
    return @floatFromInt(value);
}

fn release(result: cuda.Error!void) void {
    result catch |err| std.log.err("CUDA cleanup failed: {t}", .{err});
}

/// Machine measurements E1 to E3 of docs/design/architecture.md: grid barrier,
/// empty kernel launches, JIT. Uses one CUDA context and under 1 MiB of device
/// memory. The SM clock is not read here: record `nvidia-smi` around the run.
fn measure(io: std.Io, out: *std.Io.Writer) (Error || std.Io.Writer.Error)!void {
    try cuda.init();
    const device = try cuda.Device.get(0);
    const context = try cuda.Context.create(device, .{});
    defer release(context.destroy());
    const info = try cuda.memInfo();
    if (asFloat(info.used()) / (1024.0 * 1024.0 * 1024.0) + 0.01 > vram_limit_gib) return error.VramBudgetExceeded;

    var name_buffer: [128]u8 = undefined;
    const sms: u32 = @intCast(try device.attribute(.multiprocessor_count));
    try out.print("{s}, {d} SMs, {d} MiB used on the card\n", .{ try device.name(&name_buffer), sms, info.used() >> 20 });

    const ptx = neutrino.kernels_ptx;
    const jit = try bench.jit(io, ptx);
    try out.print("\nE3  JIT of the embedded PTX ({d} bytes): {d:.1} ms (driver), {d:.1} ms (load call)\n", .{ jit.ptx_bytes, jit.driver_ms, jit.wall_ms });
    try out.writeAll("    a driver time of 0 is a JIT cache hit: rerun with CUDA_CACHE_DISABLE=1\n");

    var jit_info: cuda.Jit = .{};
    const module = try cuda.Module.loadPtx(ptx, &jit_info);
    defer release(module.unload());
    const stream = try cuda.Stream.create(.{});
    defer release(stream.destroy());
    const control = try cuda.memory.alloc(256);
    defer release(cuda.memory.free(control));
    try cuda.memory.memsetD8(control, 0, 256);
    var base: u32 = 0;

    // Bring the SM clock up before anything is timed.
    _ = try bench.barrier(module, stream, control, &base, sms, 128, true, 300_000);
    try out.flush();

    try out.writeAll("\nE1  grid barrier, device time per barrier (50 000 in a row, nothing between)\n");
    try out.writeAll("    CTAs x threads     fenced      bare\n");
    inline for (.{ 1, 2, 4 }) |per_sm| {
        inline for (.{ 32, 128, 256 }) |lanes| {
            const fenced = try bench.barrier(module, stream, control, &base, sms * per_sm, lanes, true, 50_000);
            const bare = try bench.barrier(module, stream, control, &base, sms * per_sm, lanes, false, 50_000);
            try out.print("    {d:>4} x {d:<3}     {d:>7.0} ns  {d:>7.0} ns\n", .{ fenced.workers, lanes, fenced.ns_each, bare.ns_each });
            try out.flush();
        }
    }

    try out.writeAll("\nE2  empty kernels, microseconds per kernel\n");
    try out.writeAll("    grid          how                 queue    wall  device\n");
    inline for (.{ .{ 1, 32 }, .{ sms, 128 } }) |shape| {
        // First round warms the launch path up; the second is reported.
        _ = try bench.launches(io, module, stream, shape[0], shape[1], 2000);
        const direct = try bench.launches(io, module, stream, shape[0], shape[1], 2000);
        try out.print("    {d:>3} x {d:<3}     2000 launches     {d:>6.2}  {d:>6.2}  {d:>6.2}\n", .{ direct.workers, direct.lanes, direct.queue_us, direct.wall_us, direct.device_us });
        const replay = try bench.graphReplay(io, module, stream, shape[0], shape[1], 2000, 5);
        try out.print("    {d:>3} x {d:<3}     graph, 2000 nodes {d:>6.2}  {d:>6.2}  {d:>6.2}   (built in {d:.1} ms)\n", .{ replay.workers, replay.lanes, replay.queue_us, replay.wall_us, replay.device_us, replay.build_ms });
        try out.flush();
    }
}

/// Prints how far the dump in `other_path` is from the one in `reference_path`:
/// each tap they share, summarised over positions and slots, then the logits.
fn compareDumps(gpa: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, reference_path: []const u8, other_path: []const u8) Error!void {
    var reference = try validate.Dump.open(gpa, io, .cwd(), reference_path);
    defer reference.deinit();
    var other = try validate.Dump.open(gpa, io, .cwd(), other_path);
    defer other.deinit();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();

    inline for (.{ .{ "reference", &reference }, .{ "other", &other } }) |side| {
        const manifest = side[1].manifest;
        try out.print("{s:<9} {s}, {s}, taps {s}, {d} tokens, {d} tensors\n", .{
            side[0], manifest.backend, manifest.mode, manifest.taps, manifest.tokens.len, manifest.tensors.len,
        });
    }
    if (!std.mem.eql(i32, reference.manifest.tokens, other.manifest.tokens)) {
        try out.writeAll("the two dumps are not of the same tokens: nothing to compare\n");
        return;
    }

    const report = try validate.compare.tensors(arena_state.allocator(), &reference, &other);
    if (report.taps.len != 0) {
        try out.writeAll("\ntap                        n   rel RMS worst (pos, slot)     mean   max abs   min cos\n");
        for (report.taps) |tap| {
            if (tap.int_total != 0) {
                try out.print("{s:<24} {d:>4}   {d} of {d} indices differ\n", .{ tap.name, tap.count, tap.int_differ, tap.int_total });
                continue;
            }
            try out.print("{s:<24} {d:>4}   {e:>9.2} ({d:>3}, {d:>3})  {e:>9.2} {e:>9.2}  {d:.6}", .{
                tap.name, tap.count, tap.worst_rel_rms, tap.worst_position, tap.worst_slot, tap.meanRelRms(), tap.worst_max_abs, tap.worst_cosine,
            });
            if (tap.incomparable != 0) try out.print("  ({d} incomparable)", .{tap.incomparable});
            if (tap.non_finite != 0) try out.print("  ({d} non-finite values)", .{tap.non_finite});
            try out.writeAll("\n");
        }
        try out.print("tensors only in the reference: {d}, only in the other: {d}\n", .{ report.only_reference, report.only_other });
    }

    const logits = validate.compare.logits(&reference, &other);
    try out.print("\nlogits over {d} positions: KL mean {e:.3}, max {e:.3} (position {d}); same top-1 on {d}; max |diff| {d:.4}\n", .{
        logits.positions, logits.mean_kl, logits.max_kl, logits.max_kl_position, logits.same_top, logits.max_abs,
    });
}
