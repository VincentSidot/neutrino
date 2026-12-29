//! Focused GPU regression harness for `#168`: NemoChonk `g8i8` + Heretic LoRA
//! `>= 3000`-token super-chunk prefill (`max_chunk > max_hot_wave_slots = 2048`)
//! + MTP decode + clean VRAM release.
//!
//! 1. Zero-weight exact-capacity kernel test (`< 120 MiB` VRAM, ~5 s under
//!    `compute-sanitizer --tool memcheck --leak-check full` & `synccheck`):
//!    allocates `d_hot_h1*` to exact `max_hot_wave_slots = 2048` slots and runs
//!    a single 3,100-token expert through `nextPrefillWave` + `g8i8HotW1PrefillKernel`
//!    -> `rht256QuantQ8Kernel` -> `g8i8HotW2PrefillKernel` (plus MXFP4 scalar).
//! 2. Full 95B `g8i8 + Heretic LoRA` 3,100-token super-chunk parity check
//!    (`chunk=512 == chunk=3100`) + MTP decode (set `NEUTRINO_SKIP_95B=1` when
//!    running fast sanitizer-only verification).

const std = @import("std");
const cuda = @import("cuda");
const tokenizer = @import("tokenizer");
const nemochonk = @import("nemochonk");

const default_model_dir =
    "/home/vsidot/.cache/huggingface/hub/" ++
    "models--mistralai--NemoChonk-Nano-95B-A7B-Preview/" ++
    "snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2";
const default_g8i8_dir = "/home/vsidot/dev/perso/python/chimera/outputs/nemochonk_g8i8_v1/layers";
const default_lora_dir = "/home/vsidot/.local/share/neutrino/loras/nemochonk-nano-95b-heretic-lora";

fn buildPromptTokens(gpa: std.mem.Allocator, tok: *const tokenizer.tekken.TekkenTokenizer, target_len: usize) ![]u32 {
    const passage =
        "The design of modern hybrid large language models combines linear-time recurrent state-space " ++
        "mixers such as Gated DeltaProduct with periodic full or sparse multi-query attention layers " ++
        "and fine-grained Mixture-of-Experts feed-forward blocks. On a single consumer GPU with 24 GiB " ++
        "of high-bandwidth HBM2e memory and 64 GiB of host DDR4 RAM, maximizing prompt prefill " ++
        "throughput requires reading dense weights once per token chunk via INT8 Tensor Core IMMA.16832 " ++
        "tiles while deduplicating routed experts across the batch.\n\n";

    const base_ids = try tok.encode(gpa, passage, true);
    defer gpa.free(base_ids);

    const out = try gpa.alloc(u32, target_len);
    out[0] = base_ids[0];
    const body = if (base_ids.len > 1) base_ids[1..] else base_ids;
    var i: usize = 1;
    while (i < target_len) : (i += 1) {
        out[i] = body[(i - 1) % body.len];
    }
    return out;
}

test "g8i8 and mxfp4 prefill kernels stay strictly in-bounds on 3100-slot single expert (#168 sanitizer)" {
    const gpa = std.testing.allocator;
    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.warn("ctx destroy failed: {t}", .{err});

    var jit: cuda.Jit = .{};
    var module = try cuda.Module.loadPtx(nemochonk.kernel_image, &jit);
    defer module.unload() catch |err| std.log.warn("module unload failed: {t}", .{err});

    const k_g8_w1 = try module.function("g8i8HotW1PrefillKernel");
    const k_g8_w2 = try module.function("g8i8HotW2PrefillKernel");
    const k_g8_w1_imma = try module.function("g8i8HotW1ImmaKernel");
    const k_g8_w2_imma = try module.function("g8i8HotW2ImmaKernel");
    const k_mx_w1 = try module.function("mxfp4HotW1PrefillKernel");
    const k_mx_w2 = try module.function("mxfp4HotW2PrefillKernel");
    const k_rht_q8 = try module.function("rht256QuantQ8Kernel");
    const k_q8 = try module.function("quantizeQ8Kernel");

    var stream = try cuda.Stream.create(.{ .non_blocking = true });
    defer stream.destroy() catch |err| std.log.warn("stream destroy failed: {t}", .{err});

    const n_tok: u32 = 3100;
    const wave_cap: u32 = nemochonk.prefill.max_hot_wave_slots;

    // Exact wave-buffer capacities (`2048` slots) — zero slack so any OOB write trips memcheck immediately!
    const d_g8_slab = try cuda.memory.alloc(nemochonk.loader.g8i8_slab_bytes);
    defer cuda.memory.free(d_g8_slab) catch {};
    const d_mx_slab = try cuda.memory.alloc(nemochonk.loader.slab_total_bytes);
    defer cuda.memory.free(d_mx_slab) catch {};
    const d_slabs = try cuda.memory.alloc(4);
    defer cuda.memory.free(d_slabs) catch {};
    const d_offsets = try cuda.memory.alloc(8);
    defer cuda.memory.free(d_offsets) catch {};
    const d_toks = try cuda.memory.alloc(@as(usize, n_tok) * 4);
    defer cuda.memory.free(d_toks) catch {};
    const d_x_q8 = try cuda.memory.alloc(@as(usize, n_tok) * 768);
    defer cuda.memory.free(d_x_q8) catch {};
    const d_x_sc = try cuda.memory.alloc(@as(usize, n_tok) * 24 * 4);
    defer cuda.memory.free(d_x_sc) catch {};
    const d_hot_h1 = try cuda.memory.alloc(@as(usize, wave_cap) * 4096 * 4);
    defer cuda.memory.free(d_hot_h1) catch {};
    const d_hot_h1_q8 = try cuda.memory.alloc(@as(usize, wave_cap) * 4096);
    defer cuda.memory.free(d_hot_h1_q8) catch {};
    const d_hot_h1_sc = try cuda.memory.alloc(@as(usize, wave_cap) * 128 * 4);
    defer cuda.memory.free(d_hot_h1_sc) catch {};
    const d_hot_out = try cuda.memory.alloc(@as(usize, n_tok) * 10 * 768 * 4);
    defer cuda.memory.free(d_hot_out) catch {};
    const n_tiles: u32 = (n_tok + 31) / 32;
    const d_tiles = try cuda.memory.alloc(@as(usize, n_tiles) * 4);
    defer cuda.memory.free(d_tiles) catch {};

    try cuda.memory.memsetD8Async(d_g8_slab, 0x11, nemochonk.loader.g8i8_slab_bytes, stream);
    try cuda.memory.memsetD8Async(d_mx_slab, 0x22, nemochonk.loader.slab_total_bytes, stream);
    try cuda.memory.memsetD8Async(d_x_q8, 0x05, @as(usize, n_tok) * 768, stream);
    try cuda.memory.memsetD8Async(d_x_sc, 0, @as(usize, n_tok) * 24 * 4, stream);
    try cuda.memory.memsetD8Async(d_hot_out, 0, @as(usize, n_tok) * 10 * 768 * 4, stream);

    const h_slabs = [_]u32{0};
    const h_offsets = [_]u32{ 0, n_tok };
    const h_toks = try gpa.alloc(u32, n_tok);
    defer gpa.free(h_toks);
    for (h_toks, 0..) |*t, i| t.* = (@as(u32, @intCast(i)) << 4) | 0;
    const h_tiles = try gpa.alloc(u32, n_tiles);
    defer gpa.free(h_tiles);
    {
        var s: u32 = 0;
        var ti: usize = 0;
        while (s < n_tok) : (ti += 1) {
            const cnt: u32 = @min(@as(u32, 32), n_tok - s);
            h_tiles[ti] = (s << 15) | ((cnt - 1) << 10) | 0;
            s += cnt;
        }
    }

    try cuda.memory.copyHtoDAsync(d_slabs, std.mem.sliceAsBytes(&h_slabs), stream);
    try cuda.memory.copyHtoDAsync(d_offsets, std.mem.sliceAsBytes(&h_offsets), stream);
    try cuda.memory.copyHtoDAsync(d_toks, std.mem.sliceAsBytes(h_toks), stream);
    try cuda.memory.copyHtoDAsync(d_tiles, std.mem.sliceAsBytes(h_tiles), stream);

    // 1. g8i8 single-expert 3100-slot wave launch (`2048` + `1052`)
    var u_cur: u32 = 0;
    var slot_cur: u32 = 0;
    var n_waves: u32 = 0;
    while (nemochonk.prefill.nextPrefillWave(&h_offsets, 1, &u_cur, &slot_cur, wave_cap)) |w| {
        const n_slots = w.slot_limit - w.slot_base;
        const n_elem = n_slots * 4096;
        try cuda.launch(k_g8_w1, .{
            .grid = .{ .x = 1024, .y = w.n_u },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ d_g8_slab, d_slabs, d_offsets, d_toks, d_x_q8, d_x_sc, d_hot_h1, w.u_base, w.slot_base, w.slot_limit });
        try cuda.launch(k_rht_q8, .{
            .grid = .{ .x = n_elem / 256 },
            .block = .{ .x = 32 },
            .stream = stream,
        }, .{ d_hot_h1, d_hot_h1_q8, d_hot_h1_sc });
        try cuda.launch(k_g8_w2, .{
            .grid = .{ .x = 192, .y = w.n_u },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ d_g8_slab, d_slabs, d_offsets, d_toks, d_hot_h1_q8, d_hot_h1_sc, d_hot_out, w.u_base, w.slot_base, w.slot_limit });
        n_waves += 1;
    }
    try std.testing.expectEqual(@as(u32, 2), n_waves);

    // 1b. g8i8 IMMA.16832 single-expert 3100-slot wave launch (`2048` + `1052`, #198)
    var t_cur: u32 = 0;
    n_waves = 0;
    while (t_cur < n_tiles) {
        const first_desc = h_tiles[t_cur];
        const slot_base: u32 = first_desc >> 15;
        var t_next: u32 = t_cur + 1;
        var wave_end: u32 = slot_base + (((first_desc >> 10) & 0x1f) + 1);
        while (t_next < n_tiles) {
            const d = h_tiles[t_next];
            const end_s = (d >> 15) + (((d >> 10) & 0x1f) + 1);
            if (end_s - slot_base > wave_cap) break;
            wave_end = end_s;
            t_next += 1;
        }
        const n_wave_tiles = t_next - t_cur;
        const n_wave_slots = wave_end - slot_base;
        const d_wave_tiles = d_tiles + @as(usize, t_cur) * 4;
        try cuda.launch(k_g8_w1_imma, .{
            .grid = .{ .x = 64, .y = n_wave_tiles },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ d_g8_slab, d_slabs, d_wave_tiles, d_toks, d_x_q8, d_x_sc, d_hot_h1, slot_base });
        try cuda.launch(k_rht_q8, .{
            .grid = .{ .x = (n_wave_slots * 4096) / 256 },
            .block = .{ .x = 32 },
            .stream = stream,
        }, .{ d_hot_h1, d_hot_h1_q8, d_hot_h1_sc });
        try cuda.launch(k_g8_w2_imma, .{
            .grid = .{ .x = 12, .y = n_wave_tiles },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ d_g8_slab, d_slabs, d_wave_tiles, d_toks, d_hot_h1_q8, d_hot_h1_sc, d_hot_out, slot_base });
        t_cur = t_next;
        n_waves += 1;
    }
    try std.testing.expectEqual(@as(u32, 2), n_waves);

    // 2. mxfp4 scalar single-expert 3100-slot wave launch (`2048` + `1052`)
    u_cur = 0;
    slot_cur = 0;
    n_waves = 0;
    while (nemochonk.prefill.nextPrefillWave(&h_offsets, 1, &u_cur, &slot_cur, wave_cap)) |w| {
        const n_slots = w.slot_limit - w.slot_base;
        const n_elem = n_slots * 4096;
        try cuda.launch(k_mx_w1, .{
            .grid = .{ .x = 1024, .y = w.n_u },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ d_mx_slab, d_slabs, d_offsets, d_toks, d_x_q8, d_x_sc, d_hot_h1, w.u_base, w.slot_base, w.slot_limit });
        try cuda.launch(k_q8, .{
            .grid = .{ .x = (n_elem + 255) / 256 },
            .block = .{ .x = 256 },
            .stream = stream,
        }, .{ d_hot_h1, d_hot_h1_q8, d_hot_h1_sc, n_elem });
        try cuda.launch(k_mx_w2, .{
            .grid = .{ .x = 192, .y = w.n_u },
            .block = .{ .x = 128 },
            .stream = stream,
        }, .{ d_mx_slab, d_slabs, d_offsets, d_toks, d_hot_h1_q8, d_hot_h1_sc, d_hot_out, w.u_base, w.slot_base, w.slot_limit });
        n_waves += 1;
    }
    try std.testing.expectEqual(@as(u32, 2), n_waves);
    try stream.synchronize();
}

test "g8i8HotW1/W2ImmaKernel matches g8i8HotW1/W2PrefillKernel within 1e-4 rel_l2 (#198)" {
    const gpa = std.testing.allocator;
    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.warn("ctx destroy failed: {t}", .{err});

    var jit: cuda.Jit = .{};
    var module = try cuda.Module.loadPtx(nemochonk.kernel_image, &jit);
    defer module.unload() catch |err| std.log.warn("module unload failed: {t}", .{err});

    const k_g8_w1_ref = try module.function("g8i8HotW1PrefillKernel");
    const k_g8_w2_ref = try module.function("g8i8HotW2PrefillKernel");
    const k_g8_w1_imma = try module.function("g8i8HotW1ImmaKernel");
    const k_g8_w2_imma = try module.function("g8i8HotW2ImmaKernel");
    const k_rht_q8 = try module.function("rht256QuantQ8Kernel");

    var stream = try cuda.Stream.create(.{ .non_blocking = true });
    defer stream.destroy() catch |err| std.log.warn("stream destroy failed: {t}", .{err});

    // 2 repacked SoA g8i8 slabs + 73 tokens split (45 + 28) across both experts (exercises
    // full 32-token tiles, partial tail tiles, indirect row gather, and multi-slab addressing).
    const n_exp: u32 = 2;
    const n_tok: u32 = 73;
    const slab_bytes = nemochonk.loader.g8i8_slab_bytes;

    var prng: std.Random.DefaultPrng = .init(0x198_1a4a);
    const rng = prng.random();

    const h_slabs_data = try gpa.alloc(u8, n_exp * slab_bytes);
    defer gpa.free(h_slabs_data);
    for (0..n_exp) |e| {
        const sbuf = h_slabs_data[e * slab_bytes ..][0..slab_bytes];
        rng.bytes(sbuf[nemochonk.loader.g8i8_w1_codes_off..][0 .. 4096 * 192]);
        rng.bytes(sbuf[nemochonk.loader.g8i8_w2_codes_off..][0 .. 768 * 1024]);
        const w1_sc = sbuf[nemochonk.loader.g8i8_w1_scales_off..][0 .. 4096 * 6];
        for (0..4096 * 3) |i| {
            const sc: f16 = @floatCast(0.004 + rng.float(f32) * 0.008);
            std.mem.writeInt(u16, w1_sc[i * 2 ..][0..2], @bitCast(sc), .little);
        }
        const w2_sc = sbuf[nemochonk.loader.g8i8_w2_scales_off..][0 .. 768 * 32];
        for (0..768 * 16) |i| {
            const sc: f16 = @floatCast(0.002 + rng.float(f32) * 0.005);
            std.mem.writeInt(u16, w2_sc[i * 2 ..][0..2], @bitCast(sc), .little);
        }
    }

    const h_x_f32 = try gpa.alloc(f32, @as(usize, n_tok) * 768);
    defer gpa.free(h_x_f32);
    for (h_x_f32) |*v| v.* = rng.floatNorm(f32) * 0.4;

    const h_uniq_slabs = [_]u32{ 0, 1 };
    const h_offsets = [_]u32{ 0, 45, 73 };
    const h_tiles = [_]u32{
        (0 << 15) | ((32 - 1) << 10) | 0,
        (32 << 15) | ((13 - 1) << 10) | 0,
        (45 << 15) | ((28 - 1) << 10) | 1,
    };
    var h_toks: [n_tok]u32 = undefined;
    for (0..n_tok) |i| {
        // Non-identity token permutation + varying kslot to stress indirect gather & scatter.
        const tok_id: u32 = @intCast((i * 19 + 7) % n_tok);
        const kslot: u32 = @intCast(i % 10);
        h_toks[i] = (tok_id << 4) | kslot;
    }

    const d_pool = try cuda.memory.alloc(h_slabs_data.len);
    defer cuda.memory.free(d_pool) catch {};
    const d_slabs = try cuda.memory.alloc(8);
    defer cuda.memory.free(d_slabs) catch {};
    const d_offsets = try cuda.memory.alloc(12);
    defer cuda.memory.free(d_offsets) catch {};
    const d_tiles = try cuda.memory.alloc(h_tiles.len * 4);
    defer cuda.memory.free(d_tiles) catch {};
    const d_toks = try cuda.memory.alloc(h_toks.len * 4);
    defer cuda.memory.free(d_toks) catch {};
    const d_x_f32 = try cuda.memory.alloc(h_x_f32.len * 4);
    defer cuda.memory.free(d_x_f32) catch {};
    const d_x_q8 = try cuda.memory.alloc(@as(usize, n_tok) * 768);
    defer cuda.memory.free(d_x_q8) catch {};
    const d_x_sc = try cuda.memory.alloc(@as(usize, n_tok) * 24 * 4);
    defer cuda.memory.free(d_x_sc) catch {};
    const d_h1_ref = try cuda.memory.alloc(@as(usize, n_tok) * 4096 * 4);
    defer cuda.memory.free(d_h1_ref) catch {};
    const d_h1_imma = try cuda.memory.alloc(@as(usize, n_tok) * 4096 * 4);
    defer cuda.memory.free(d_h1_imma) catch {};
    const d_h1_q8 = try cuda.memory.alloc(@as(usize, n_tok) * 4096);
    defer cuda.memory.free(d_h1_q8) catch {};
    const d_h1_sc = try cuda.memory.alloc(@as(usize, n_tok) * 128 * 4);
    defer cuda.memory.free(d_h1_sc) catch {};
    const out_elems: usize = @as(usize, n_tok) * 10 * 768;
    const d_out_ref = try cuda.memory.alloc(out_elems * 4);
    defer cuda.memory.free(d_out_ref) catch {};
    const d_out_imma = try cuda.memory.alloc(out_elems * 4);
    defer cuda.memory.free(d_out_imma) catch {};

    try cuda.memory.copyHtoDAsync(d_pool, h_slabs_data, stream);
    try cuda.memory.copyHtoDAsync(d_slabs, std.mem.sliceAsBytes(&h_uniq_slabs), stream);
    try cuda.memory.copyHtoDAsync(d_offsets, std.mem.sliceAsBytes(&h_offsets), stream);
    try cuda.memory.copyHtoDAsync(d_tiles, std.mem.sliceAsBytes(&h_tiles), stream);
    try cuda.memory.copyHtoDAsync(d_toks, std.mem.sliceAsBytes(&h_toks), stream);
    try cuda.memory.copyHtoDAsync(d_x_f32, std.mem.sliceAsBytes(h_x_f32), stream);
    try cuda.memory.memsetD8Async(d_out_ref, 0, out_elems * 4, stream);
    try cuda.memory.memsetD8Async(d_out_imma, 0, out_elems * 4, stream);

    try cuda.launch(k_rht_q8, .{
        .grid = .{ .x = (n_tok * 768) / 256 },
        .block = .{ .x = 32 },
        .stream = stream,
    }, .{ d_x_f32, d_x_q8, d_x_sc });

    // Reference scalar dp4a path
    try cuda.launch(k_g8_w1_ref, .{
        .grid = .{ .x = 1024, .y = n_exp },
        .block = .{ .x = 128 },
        .stream = stream,
    }, .{ d_pool, d_slabs, d_offsets, d_toks, d_x_q8, d_x_sc, d_h1_ref, @as(u32, 0), @as(u32, 0), n_tok });
    try cuda.launch(k_rht_q8, .{
        .grid = .{ .x = (n_tok * 4096) / 256 },
        .block = .{ .x = 32 },
        .stream = stream,
    }, .{ d_h1_ref, d_h1_q8, d_h1_sc });
    try cuda.launch(k_g8_w2_ref, .{
        .grid = .{ .x = 192, .y = n_exp },
        .block = .{ .x = 128 },
        .stream = stream,
    }, .{ d_pool, d_slabs, d_offsets, d_toks, d_h1_q8, d_h1_sc, d_out_ref, @as(u32, 0), @as(u32, 0), n_tok });

    // IMMA.16832 Tensor Core path
    try cuda.launch(k_g8_w1_imma, .{
        .grid = .{ .x = 64, .y = @as(u32, @intCast(h_tiles.len)) },
        .block = .{ .x = 128 },
        .stream = stream,
    }, .{ d_pool, d_slabs, d_tiles, d_toks, d_x_q8, d_x_sc, d_h1_imma, @as(u32, 0) });
    try cuda.launch(k_rht_q8, .{
        .grid = .{ .x = (n_tok * 4096) / 256 },
        .block = .{ .x = 32 },
        .stream = stream,
    }, .{ d_h1_imma, d_h1_q8, d_h1_sc });
    try cuda.launch(k_g8_w2_imma, .{
        .grid = .{ .x = 12, .y = @as(u32, @intCast(h_tiles.len)) },
        .block = .{ .x = 128 },
        .stream = stream,
    }, .{ d_pool, d_slabs, d_tiles, d_toks, d_h1_q8, d_h1_sc, d_out_imma, @as(u32, 0) });

    try stream.synchronize();

    const h1_ref = try gpa.alloc(f32, @as(usize, n_tok) * 4096);
    defer gpa.free(h1_ref);
    const h1_imma = try gpa.alloc(f32, @as(usize, n_tok) * 4096);
    defer gpa.free(h1_imma);
    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(h1_ref), d_h1_ref);
    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(h1_imma), d_h1_imma);

    var h1_diff_sq: f64 = 0.0;
    var h1_ref_sq: f64 = 0.0;
    for (h1_ref, h1_imma) |r, g| {
        const d = @as(f64, g) - @as(f64, r);
        h1_diff_sq += d * d;
        h1_ref_sq += @as(f64, r) * @as(f64, r);
    }
    try std.testing.expect(h1_ref_sq > 0.0);
    try std.testing.expect(@sqrt(h1_diff_sq / h1_ref_sq) < 1e-4);

    const out_ref = try gpa.alloc(f32, out_elems);
    defer gpa.free(out_ref);
    const out_imma = try gpa.alloc(f32, out_elems);
    defer gpa.free(out_imma);
    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out_ref), d_out_ref);
    try cuda.memory.copyDtoH(std.mem.sliceAsBytes(out_imma), d_out_imma);

    var out_diff_sq: f64 = 0.0;
    var out_ref_sq: f64 = 0.0;
    for (out_ref, out_imma) |r, g| {
        const d = @as(f64, g) - @as(f64, r);
        out_diff_sq += d * d;
        out_ref_sq += @as(f64, r) * @as(f64, r);
    }
    try std.testing.expect(out_ref_sq > 0.0);
    try std.testing.expect(@sqrt(out_diff_sq / out_ref_sq) < 1e-4);
}

test "NemoChonk g8i8 + Heretic LoRA 3100-token super-chunk prefill wave-slicing regression (#168)" {
    if (std.c.getenv("NEUTRINO_SKIP_95B") != null) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const idx_check = std.Io.Dir.cwd().openFile(io, default_model_dir ++ "/params.json", .{ .mode = .read_only }) catch {
        return error.SkipZigTest;
    };
    idx_check.close(io);
    const g8_check = std.Io.Dir.cwd().openFile(io, default_g8i8_dir ++ "/blk.05.g8i8.bin", .{ .mode = .read_only }) catch {
        return error.SkipZigTest;
    };
    g8_check.close(io);
    const has_lora = blk: {
        if (std.Io.Dir.cwd().openDir(io, default_lora_dir, .{})) |d| {
            d.close(io);
            break :blk true;
        } else |_| break :blk false;
    };

    try cuda.init();
    const dev = try cuda.Device.get(0);
    var ctx = try cuda.Context.create(dev, .{});
    defer ctx.destroy() catch |err| std.log.warn("ctx destroy failed: {t}", .{err});

    var stderr_buf: [4096]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writer(io, &stderr_buf);
    const out = &stderr_w.interface;

    var tok = try tokenizer.tekken.TekkenTokenizer.loadFile(gpa, io, default_model_dir ++ "/tekken.json");
    defer tok.deinit();

    // 3,100 tokens > max_hot_wave_slots (2048): exercises both single-expert wave splitting
    // on hot slabs AND streamed cold slabs in silent mode (cpu_workers=0) under g8i8 + LoRA.
    const prompt_3100 = try buildPromptTokens(gpa, &tok, 3100);
    defer gpa.free(prompt_3100);

    var eng = try nemochonk.NemoChonkEngine.init(gpa, io, default_model_dir, .{
        .max_ctx = 16_384,
        .kv_mode = .sealkv_q4_1,
        .hot_expert_budget_mib = 10_000,
        .cold_policy = .silent,
        .enable_promotion = false,
        .g8i8_dir = default_g8i8_dir,
        .lora_path = if (has_lora) default_lora_dir else null,
        .lora_scale = 1.0,
        .lora_mode = .auto,
    });
    defer eng.deinit();

    // Reference: chunk=512 (never exceeds 2048 slots/expert).
    try eng.resetState();
    const ref_st = try nemochonk.prefill.prefillBatched(&eng, prompt_3100, 0, .{
        .chunk_size = 512,
        .pcie_stream_min_cnt = 8,
        .populate_mtp = true,
        .compute_last_logits = true,
    });

    // Regression case (#168): chunk=3100 (> 2048) triggers wave splitting in both hot & streamed-cold g8i8 paths.
    try eng.resetState();
    const got_st = try nemochonk.prefill.prefillBatched(&eng, prompt_3100, 0, .{
        .chunk_size = 3100,
        .pcie_stream_min_cnt = 8,
        .populate_mtp = true,
        .compute_last_logits = true,
    });

    var gen_ids: std.ArrayList(u32) = .empty;
    defer gen_ids.deinit(gpa);
    _ = try nemochonk.mtp.decodeMtpLoop(
        &eng,
        gpa,
        @intCast(prompt_3100.len - 1),
        got_st.next_token,
        8,
        2,
        tok.eos_id,
        &gen_ids,
    );

    const mem = try cuda.memInfo();
    const used_mib = (mem.total - mem.free) >> 20;
    const sec = @as(f64, @floatFromInt(got_st.total_ns)) / 1e9;
    try out.print(
        "\n[g8i8-3100-regression] lora={} | chunk=512 top1={d} vs chunk=3100 top1={d} | {d:.1} tok/s ({d:.2}s) | decoded={d} | VRAM={d} MiB\n",
        .{ has_lora, ref_st.next_token, got_st.next_token, 3100.0 / sec, sec, gen_ids.items.len, used_mib },
    );
    try out.flush();
    try std.testing.expectEqual(ref_st.next_token, got_st.next_token);
    try std.testing.expect(gen_ids.items.len > 0);
    try std.testing.expect(used_mib <= 22_000);
}
