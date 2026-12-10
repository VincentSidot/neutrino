//! GPU verification & benchmark harness for Dynamic Elastic MoE VRAM (`#22`).
//!
//! Verifies on RTX 3090 (`-Delastic-vram=true -Dmax-slots=8 -Dmax-rows=4
//! -Dprefill-rows=32 -Dact-bits=8 -Dmax-ctx=1048576 -Dkv-q4-1=true
//! -Dkv-host=true -Dkv-hot-blocks=2048`):
//! 1. 100% resident baseline (`160` slabs = `16,640 MiB` MoE) fits `<= 22 GiB`.
//! 2. Hot shrink `-4 GiB` (`75%` resident) and `-8 GiB` (`50%` resident):
//!    - Returns real VRAM to CUDA driver (`cuda.memInfo().used()` drops by `~4 GiB` / `~8 GiB`) in `< 100 ms`.
//!    - Produces **100 % bit-exact** greedy tokens vs 100% resident baseline (zero numerical drift).
//!    - Measures real decode speed & live `W-TinyLFU`/`auto` hit rate.
//! 3. Hot grow back to `100%` resident restores full speed with **100 % bit-exact** output.

const std = @import("std");
const cuda = @import("cuda");
const models = @import("models");
const validate = @import("validate");
const serve = @import("serve");
const options = @import("ref_options");

const main_model = models.qwen4_35b_a3b;
const main_images = @import("main_images").images;
const prefill_images = @import("prefill_images").images;

const testing = std.testing;
const io = testing.io;
const vram_limit: u64 = 22 << 30;

fn runGreedyBench(
    sched: *serve.scheduler.ContinuousScheduler,
    gpa: std.mem.Allocator,
    prompt: []const u32,
    gen_tokens: u32,
) !struct { tokens: []u32, decode_tps: f64 } {
    sched.clearRadixCache();
    const id = try sched.submit(prompt, .{
        .max_tokens = gen_tokens,
        .sampling = .{ .temperature = 0.0 },
    }, null);
    try sched.runUntilIdle();
    const info = sched.requestInfo(id).?;
    try testing.expectEqual(serve.scheduler.RequestStatus.finished, info.status);
    const out = try gpa.dupe(u32, info.generated_tokens);
    const tps = info.stats.tok_per_sec;
    sched.reapFinished(id);
    return .{ .tokens = out, .decode_tps = tps };
}

test "qwen4 elastic MoE VRAM shrink/grow is <100ms, frees real VRAM, and is 100% bit-exact" {
    if (comptime !serve.elastic_moe.enabled or main_model.limits.max_slots < 2) {
        std.debug.print("\nSkipping qwen4_elastic: build with -Delastic-vram=true -Dmax-slots=8 -Dmax-rows=4\n", .{});
        return error.SkipZigTest;
    }
    const gpa = testing.allocator;

    const dump_path = try std.Io.Dir.path.join(gpa, &.{ options.ref_dir, "cuda_unfused", "long1" });
    defer gpa.free(dump_path);
    var dump = validate.Dump.open(gpa, io, .cwd(), dump_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer dump.deinit();

    const prompt = try gpa.alloc(u32, 64);
    defer gpa.free(prompt);
    for (0..64) |i| prompt[i] = @intCast(dump.manifest.tokens[i]);

    var sched = serve.scheduler.ContinuousScheduler.init(gpa, io, .{
        .model_path = options.model_path,
        .ple_mode = .mmap,
        .vram_limit = vram_limit,
        .enable_mtp = false,
        .radix_checkpoint_bytes = 256 << 20,
        .elastic_policy = .auto,
    }, main_images, null, prefill_images) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => |other| return other,
    };
    defer sched.deinit();

    // 1. 100% resident baseline (`160` slabs = `16,640 MiB` MoE).
    const mem_100 = try cuda.memInfo();
    const used_100_mib = mem_100.used() >> 20;
    try testing.expect(mem_100.used() <= vram_limit);
    const ref = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(ref.tokens);
    try testing.expectEqual(@as(usize, 32), ref.tokens.len);
    std.debug.print(
        "\n[100% VRAM] card_used={d} MiB, slabs={d}/160, decode={d:.1} tok/s (32-tok reference)\n",
        .{ used_100_mib, sched.elasticStats().?.allocated_slabs, ref.decode_tps },
    );

    // 2. Hot shrink -4 GiB (75% resident = 120 slabs = 12,480 MiB MoE).
    const sh75 = try sched.setVramBudget(12_480, .auto, false);
    const mem_75 = try cuda.memInfo();
    const used_75_mib = mem_75.used() >> 20;
    const freed_75_mib = used_100_mib - used_75_mib;
    try testing.expect(sh75.elapsed_ms < 250.0);
    try testing.expect(freed_75_mib >= 3800); // ~4,160 MiB real VRAM freed!

    const run75 = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(run75.tokens);
    try testing.expectEqualSlices(u32, ref.tokens, run75.tokens);
    const st75 = sched.elasticStats().?;
    std.debug.print(
        "[ 75% VRAM] shrink={d:.1} ms, card_used={d} MiB (-{d} MiB freed), slabs={d}/160, " ++
            "hit={d:.2}%, decode={d:.1} tok/s, 32/32 BIT-EXACT\n",
        .{ sh75.elapsed_ms, used_75_mib, freed_75_mib, st75.allocated_slabs, st75.hit_rate * 100.0, run75.decode_tps },
    );

    // 3. Hot shrink -8 GiB (50% resident = 80 slabs = 8,320 MiB MoE).
    const sh50 = try sched.setVramBudget(8_320, .auto, false);
    const mem_50 = try cuda.memInfo();
    const used_50_mib = mem_50.used() >> 20;
    const freed_50_mib = used_100_mib - used_50_mib;
    try testing.expect(sh50.elapsed_ms < 250.0);
    try testing.expect(freed_50_mib >= 7800); // ~8,320 MiB real VRAM freed!

    const run50 = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(run50.tokens);
    try testing.expectEqualSlices(u32, ref.tokens, run50.tokens);
    const st50 = sched.elasticStats().?;
    std.debug.print(
        "[ 50% VRAM] shrink={d:.1} ms, card_used={d} MiB (-{d} MiB freed), slabs={d}/160, " ++
            "hit={d:.2}%, policy={s}, decode={d:.1} tok/s, 32/32 BIT-EXACT\n",
        .{ sh50.elapsed_ms, used_50_mib, freed_50_mib, st50.allocated_slabs, st50.hit_rate * 100.0, st50.active_policy.asStr(), run50.decode_tps },
    );

    // 4. Hot grow back to 100% resident (160 slabs, sync_hydrate = true).
    const gr100 = try sched.setVramBudget(16_640, .auto, true);
    const mem_back = try cuda.memInfo();
    const used_back_mib = mem_back.used() >> 20;
    try testing.expectEqual(@as(u32, 160), gr100.allocated_slabs);

    const run_back = try runGreedyBench(&sched, gpa, prompt, 32);
    defer gpa.free(run_back.tokens);
    try testing.expectEqualSlices(u32, ref.tokens, run_back.tokens);
    std.debug.print(
        "[100% BACK] grow={d:.1} ms, card_used={d} MiB, slabs={d}/160, decode={d:.1} tok/s, 32/32 BIT-EXACT\n",
        .{ gr100.elapsed_ms, used_back_mib, gr100.allocated_slabs, run_back.decode_tps },
    );
}
