const std = @import("std");
const zlinter = @import("zlinter");
const audio_build = @import("build/audio.zig");

/// A source module that is compiled both for the host and for the GPU. It is
/// declared once and instantiated per use, so the dependency rules of
/// `docs/design/architecture.md` are enforced by what each module may import.
const Shared = struct {
    name: []const u8,
    path: []const u8,
    deps: []const *const Shared = &.{},

    /// Target-less instance, imported by host and device compilations alike.
    fn module(self: *const Shared, b: *std.Build, cache: *Cache) *std.Build.Module {
        if (cache.get(self.name)) |mod| return mod;
        const mod = b.createModule(.{ .root_source_file = b.path(self.path) });
        cache.put(self.name, mod) catch @panic("OOM");
        for (self.deps) |dep| mod.addImport(dep.name, dep.module(b, cache));
        self.addPlanOptions(mod, cache);
        return mod;
    }

    /// The model description takes the options that shape a plan, the
    /// runtime contract the one that adds the clock table: host and device
    /// compilations must build the same plan and the same contract.
    fn addPlanOptions(self: *const Shared, mod: *std.Build.Module, cache: *Cache) void {
        if (std.mem.eql(u8, self.name, "quant") or std.mem.eql(u8, self.name, "model") or std.mem.eql(u8, self.name, "runtime")) mod.addImport(plan_options_name, cache.get(plan_options_name).?);
    }

    /// Host instance used as the root of a test executable.
    fn testModule(self: *const Shared, b: *std.Build, cache: *Cache, target: std.Build.ResolvedTarget) *std.Build.Module {
        const mod = b.createModule(.{ .root_source_file = b.path(self.path), .target = target });
        for (self.deps) |dep| mod.addImport(dep.name, dep.module(b, cache));
        self.addPlanOptions(mod, cache);
        return mod;
    }
};
const Cache = std.StringHashMap(*std.Build.Module);
const plan_options_name = "plan_options";

/// Reusable build configuration loaded via `-Dprofile=<name>` (`profiles/<name>.zon`)
/// or `-Dprofile=<path.zon>`. Any explicit `-D...` flag on the command line overrides
/// the value from the profile.
const BuildProfile = struct {
    description: []const u8 = "",
    target_model: ?[]const u8 = null,
    pack: ?bool = null,
    clock: ?bool = null,
    max_rows: ?u32 = null,
    max_slots: ?u32 = null,
    prefill_rows: ?u32 = null,
    max_ctx: ?u32 = null,
    kv_q8_0: ?bool = null,
    kv_q4_1: ?bool = null,
    kv_host: ?bool = null,
    elastic_vram: ?bool = null,
    kv_hot_blocks: ?u32 = null,
    act_bits: ?u8 = null,
    mtp_draft_vocab: ?u32 = null,
    mtp_head_q4k: ?bool = null,
    mtp_ple: ?[]const u8 = null,
    enable_stt: ?bool = null,
    enable_tts: ?bool = null,
};

fn resolveProfilePath(b: *std.Build, arg: []const u8) []const u8 {
    if (std.mem.endsWith(u8, arg, ".zon") or std.mem.findScalar(u8, arg, '/') != null) {
        return arg;
    }
    return b.fmt("profiles/{s}.zon", .{arg});
}

fn loadProfile(b: *std.Build, arg: []const u8) BuildProfile {
    const path = resolveProfilePath(b, arg);
    const dir = if (std.Io.Dir.path.isAbsolute(path)) std.Io.Dir.cwd() else b.root.root_dir.handle;
    const raw = dir.readFileAllocOptions(b.graph.io, path, b.allocator, .limited(64 * 1024), .of(u8), 0) catch |err| {
        std.debug.panic("failed to read build profile '{s}' ({t}); run `zig build profiles` to list available profiles", .{ path, err });
    };
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    return std.zon.parse.fromSlice(BuildProfile, .{
        .gpa = b.allocator,
        .arena = b.allocator,
        .source = raw,
        .diagnostics = &diagnostics,
    }) catch |err| {
        std.debug.panic("invalid ZON in build profile '{s}' ({t}): {any}", .{ path, err, diagnostics });
    };
}

fn formatProfilesListing(b: *std.Build) []const u8 {
    const io = b.graph.io;
    var dir = b.root.root_dir.handle.openDir(io, "profiles", .{ .iterate = true }) catch return "No profiles/ directory found.\n";
    defer dir.close(io);

    var names: std.ArrayList([]const u8) = .empty;
    var iter = dir.iterate();
    while (iter.next(io) catch null) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".zon")) continue;
        names.append(b.allocator, b.allocator.dupe(u8, entry.name) catch @panic("OOM")) catch @panic("OOM");
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.lessThan);

    var out: std.ArrayList(u8) = .empty;
    out.appendSlice(b.allocator, "Available build profiles (use `-Dprofile=<name>`, explicit `-D...` flags override):\n") catch @panic("OOM");
    for (names.items) |file_name| {
        const stem = file_name[0 .. file_name.len - ".zon".len];
        const prof = loadProfile(b, stem);
        const line = b.fmt(
            "  {s: <18} slots={d} rows={d} prefill={d} ctx={d} act={d} kv_q4_1={} kv_host={} hot={d} elastic={} mtp_q4k={} shortlist={d}\n",
            .{
                stem,
                prof.max_slots orelse 1,
                prof.max_rows orelse 1,
                prof.prefill_rows orelse 32,
                prof.max_ctx orelse 0,
                prof.act_bits orelse 16,
                prof.kv_q4_1 orelse false,
                prof.kv_host orelse false,
                prof.kv_hot_blocks orelse 0,
                prof.elastic_vram orelse false,
                prof.mtp_head_q4k orelse false,
                prof.mtp_draft_vocab orelse 0,
            },
        );
        out.appendSlice(b.allocator, line) catch @panic("OOM");
        if (prof.description.len > 0) {
            out.appendSlice(b.allocator, b.fmt("                     {s}\n", .{prof.description})) catch @panic("OOM");
        }
    }
    return out.items;
}

/// A module whose `images` are the embedded kernel modules of a model, in
/// part order: what `engine.Engine.init` loads.
fn imagesModule(b: *std.Build, name: []const u8, images: []const std.Build.LazyPath) *std.Build.Module {
    const files = b.addWriteFiles();
    var source: []const u8 = "pub const images: []const [:0]const u8 = &.{\n";
    for (images, 0..) |image, part| {
        const file = b.fmt("{s}_{d}.bin", .{ name, part });
        _ = files.addCopyFile(image, file);
        source = b.fmt("{s}    @embedFile(\"{s}\"),\n", .{ source, file });
    }
    source = b.fmt("{s}}};\n", .{source});
    return b.createModule(.{ .root_source_file = files.add("images.zig", source) });
}

const quant: Shared = .{ .name = "quant", .path = "src/quant/root.zig" };
const model: Shared = .{ .name = "model", .path = "src/model/root.zig", .deps = &.{&quant} };
const mathx: Shared = .{ .name = "mathx", .path = "src/mathx/root.zig" };
const runtime: Shared = .{ .name = "runtime", .path = "src/runtime/root.zig", .deps = &.{ &quant, &model } };
const blocks: Shared = .{ .name = "blocks", .path = "src/blocks/root.zig", .deps = &.{ &quant, &model, &mathx } };
const models: Shared = .{ .name = "models", .path = "src/models/root.zig", .deps = &.{ &quant, &model, &blocks, &runtime } };
const shared_modules = [_]*const Shared{ &quant, &mathx, &model, &runtime, &blocks, &models };

/// Build graph. Steps: run, test, test-all-kernels, test-gpu, test-ref, profile,
/// ptx, sass, assemble, ptx-inkling, sass-inkling, assemble-inkling, fmt, lint.
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const profile_arg = b.option([]const u8, "profile", "Load build options from profiles/<name>.zon (or a .zon path); explicit -D flags override the profile");
    const prof: BuildProfile = if (profile_arg) |arg| loadProfile(b, arg) else .{};
    const target_model = b.option([]const u8, "target-model", "Default model target for run, test, ptx, sass, assemble (default: toy; inkling2_mini kept as a separate target)") orelse prof.target_model orelse "toy";

    var cache: Cache = .init(b.allocator);
    const plan_options = b.addOptions();
    plan_options.addOption(bool, "pack", b.option(bool, "pack", "Pack small phases of the fused plan in sequences (default); false launches each one alone, so that a trace times them one by one") orelse prof.pack orelse true);
    plan_options.addOption(bool, "clock", b.option(bool, "clock", "Kernels time their stages with the SM's cycle counter and add the times to a table the whole-model harness prints (tools/clock_table.py reads it)") orelse prof.clock orelse false);
    plan_options.addOption(u32, "max_rows", b.option(u32, "max-rows", "Token rows a step of the model can process (1: plain decode). Sizes the registers and the rings of the state") orelse prof.max_rows orelse 1);
    const max_slots = b.option(u32, "max-slots", "Concurrent active sequence slots for paged multi-client KV/GDN state (1: contiguous single-sequence; e.g. 8 for multi-client)") orelse prof.max_slots orelse 1;
    const is_multi_client = max_slots > 1;
    const fast_host = b.option(bool, "fast-host", "Build neutrino-serve host binary in Debug mode for <10s rebuilds (GPU kernels remain ReleaseFast)") orelse false;
    const serve_optimize: @TypeOf(optimize) = if (fast_host) .debug else if (optimize != .debug) optimize else .safe;
    plan_options.addOption(u32, "max_slots", max_slots);
    plan_options.addOption(u32, "prefill_rows", b.option(u32, "prefill-rows", "Token batch size for the companion Qwen4 batched prefill engine (default: 32, up to 1024)") orelse prof.prefill_rows orelse 32);
    plan_options.addOption(u32, "max_ctx", b.option(u32, "max-ctx", "Optional context length override in tokens (0: model default, e.g. 16384 or 32768 for Qwen4)") orelse prof.max_ctx orelse 0);
    plan_options.addOption(bool, "kv_q8_0", b.option(bool, "kv-q8-0", "Quantize QSA KV cache to q8_0 (272 B/head) and pooled indexer keys to int8 (~3x smaller KV state)") orelse prof.kv_q8_0 orelse false);
    plan_options.addOption(bool, "kv_q4_1", b.option(bool, "kv-q4-1", "Quantize QSA KV cache to SealKV 4-bit (RHT256 + asymmetric q4_1 blk32 + 16-token F16 sink, 160 B/head = 3.2x smaller than F16) and pooled indexer keys to int8") orelse prof.kv_q4_1 orelse false);
    plan_options.addOption(bool, "kv_host", b.option(bool, "kv-host", "Place full-context KV caches in zero-copy pinned host RAM for 250k-1M context") orelse prof.kv_host orelse false);
    plan_options.addOption(bool, "elastic_vram", b.option(bool, "elastic-vram", "Enable dynamic elastic MoE expert VRAM slabs + zero-copy pinned host mirror (#22)") orelse prof.elastic_vram orelse false);
    plan_options.addOption(u32, "kv_hot_blocks", b.option(u32, "kv-hot-blocks", "Per-QSA-layer VRAM hot LRU cache size in 4-token blocks when -Dkv-host=true (0 = disabled)") orelse prof.kv_hot_blocks orelse 0);
    plan_options.addOption(u8, "act_bits", b.option(u8, "act-bits", "Bits per quantised activation element for dp4a products: 16 (2 limbs, default) or 8 (1 limb, Q8_1-like)") orelse prof.act_bits orelse 16);
    plan_options.addOption(u32, "mtp_draft_vocab", b.option(u32, "mtp-draft-vocab", "Vocabulary prefix size for the MTP draft LM head (0: full vocab; e.g. 65536 or 98304 for 0-VRAM shortlist)") orelse prof.mtp_draft_vocab orelse 0);
    plan_options.addOption(bool, "mtp_head_q4k", b.option(bool, "mtp-head-q4k", "Requantize the MTP draft LM head from Q6_K to full-vocab SoA Q4_K (~273 MiB extra VRAM, zero language bias)") orelse prof.mtp_head_q4k orelse false);
    cache.put(plan_options_name, plan_options.createModule()) catch @panic("OOM");

    const profiles_cmd = b.addSystemCommand(&.{ "printf", "%s", formatProfilesListing(b) });
    profiles_cmd.has_side_effects = true;
    b.step("profiles", "List available build profiles in profiles/*.zon").dependOn(&profiles_cmd.step);

    const build_options = b.addOptions();
    build_options.addOption([]const u8, "target_model", target_model);

    // ---- Device code: Zig -> PTX --------------------------------------------
    const gpu_target = b.resolveTargetQuery(.{
        .cpu_arch = .nvptx64,
        .os_tag = .cuda,
        .cpu_model = .{ .explicit = &std.Target.nvptx.cpu.sm_86 },
    });
    // One set of kernels per model: a test or a run loads only the kernels it
    // needs. Large models are cut in parts, each a module of its own, generated
    // and assembled side by side (one module of Inkling took 49 s to generate
    // and 35 s to assemble or JIT, 2026-11-23).
    const ptx_step = b.step("ptx", "Install the selected target model's PTX in zig-out/ for reading");
    const sass_step = b.step("sass", "Assemble the selected target model's PTX with ptxas and install SASS listings");
    const assemble_step = b.step("assemble", "Assemble the selected target model's PTX with ptxas (checks inline PTX)");
    const all_kernels_step = b.step("test-all-kernels", "Compile and assemble every registered model's kernels (including Inkling)");
    const has_ptxas = b.findProgram(.{ .names = &.{"ptxas"} }) != null;
    // What a harness embeds: cubins assembled here, or PTX for the driver to
    // JIT at every first load (architecture.md section 8, choice 8).
    const use_cubin = b.option(bool, "cubin", "Embed kernels assembled by ptxas instead of PTX (default: when ptxas is installed)") orelse has_ptxas;
    // For reading machine code against its source (tools/kernels.py): the PTX
    // keeps its `.loc` directives. Such PTX is not what a harness embeds, and
    // `ptxas` only takes it once its debug sections are cut off.
    const kernel_lines = b.option(bool, "kernel-lines", "Keep source line directives in the kernels' PTX (for `zig build ptx`, read by tools/kernels.py)") orelse false;
    const KernelSet = struct { name: []const u8, parts: u32, alias: ?[]const u8 = null };
    const kernel_sets = [_]KernelSet{
        .{ .name = "toy", .parts = 1 },
        .{ .name = "expert_probe", .parts = 1 },
        .{ .name = "inkling_first_layer", .parts = 1 },
        .{ .name = "inkling2_mini", .parts = 8, .alias = "inkling" },
        .{ .name = "qwen4_first_layer", .parts = 1 },
        .{ .name = "qwen4_35b_a3b", .parts = 2, .alias = "qwen4" },
        .{ .name = "qwen4_mtp", .parts = 1 },
        .{ .name = "qwen4_prefill", .parts = 1 },
        .{ .name = "qwen4_mtp_prefill", .parts = 1 },
    };
    var ptx_of: [kernel_sets.len]std.Build.LazyPath = undefined;
    var images_of: [kernel_sets.len][]const std.Build.LazyPath = undefined;
    var selected_found = false;
    var selected_kernel_objects: [16]*std.Build.Step.Compile = undefined;
    var selected_kernel_count: usize = 0;
    for (kernel_sets, 0..) |set, idx| {
        const is_selected = std.mem.eql(u8, set.name, target_model);
        if (is_selected) selected_found = true;
        const set_ptx_step = b.step(b.fmt("ptx-{s}", .{set.name}), b.fmt("Install {s} PTX in zig-out/", .{set.name}));
        const set_sass_step = b.step(b.fmt("sass-{s}", .{set.name}), b.fmt("Assemble {s} PTX and install SASS listings", .{set.name}));
        const set_assemble_step = b.step(b.fmt("assemble-{s}", .{set.name}), b.fmt("Assemble {s} PTX with ptxas", .{set.name}));
        if (set.alias) |alias| {
            b.step(b.fmt("ptx-{s}", .{alias}), b.fmt("Install {s} PTX in zig-out/", .{set.name})).dependOn(set_ptx_step);
            b.step(b.fmt("sass-{s}", .{alias}), b.fmt("Assemble {s} PTX and install SASS listings", .{set.name})).dependOn(set_sass_step);
            b.step(b.fmt("assemble-{s}", .{alias}), b.fmt("Assemble {s} PTX with ptxas", .{set.name})).dependOn(set_assemble_step);
        }
        const images = b.allocator.alloc(std.Build.LazyPath, set.parts) catch @panic("OOM");
        for (0..set.parts) |part| {
            const name = if (set.parts == 1) b.fmt("kernels_{s}", .{set.name}) else b.fmt("kernels_{s}_{d}", .{ set.name, part });
            const set_options = b.addOptions();
            set_options.addOption([]const u8, "model", set.name);
            set_options.addOption(usize, "part", part);
            set_options.addOption(usize, "parts", set.parts);
            const kernels_mod = b.createModule(.{
                .root_source_file = b.path("src/kernels/root.zig"),
                .target = gpu_target,
                // Kernels are always optimised: Debug kernels are not a supported mode.
                .optimize = .ReleaseFast,
                .strip = if (kernel_lines) false else null,
            });
            for (shared_modules) |s| kernels_mod.addImport(s.name, s.module(b, &cache));
            kernels_mod.addOptions("kernel_options", set_options);
            const kernels = b.addObject(.{ .name = name, .root_module = kernels_mod });
            // The NVPTX backend only emits assembly; the "object" is never produced.
            const set_ptx = kernels.getEmittedAsm();
            if (part == 0) ptx_of[idx] = set_ptx;
            all_kernels_step.dependOn(&kernels.step);
            if (is_selected) {
                selected_kernel_objects[selected_kernel_count] = kernels;
                selected_kernel_count += 1;
            }
            const install_ptx = b.addInstallFile(set_ptx, b.fmt("{s}.ptx", .{name}));
            set_ptx_step.dependOn(&install_ptx.step);

            // Offline assembly with the toolkit's ptxas: what a harness
            // embeds when `use_cubin`, and what the SASS listings show.
            const ptxas = b.addSystemCommand(&.{ "ptxas", "--gpu-name", "sm_86", "-O3" });
            ptxas.addFileArg(set_ptx);
            ptxas.addArg("-o");
            const cubin = ptxas.addOutputFileArg(b.fmt("{s}.cubin", .{name}));
            set_assemble_step.dependOn(&ptxas.step);
            if (has_ptxas) all_kernels_step.dependOn(&ptxas.step);
            const cuobjdump = b.addSystemCommand(&.{ "cuobjdump", "-sass" });
            cuobjdump.addFileArg(cubin);
            const sass = cuobjdump.captureStdOut(.{});
            set_sass_step.dependOn(&b.addInstallFile(cubin, b.fmt("{s}.cubin", .{name})).step);
            set_sass_step.dependOn(&b.addInstallFile(sass, b.fmt("{s}.sass", .{name})).step);
            images[part] = if (use_cubin) cubin else set_ptx;
        }
        if (is_selected) {
            ptx_step.dependOn(set_ptx_step);
            sass_step.dependOn(set_sass_step);
            assemble_step.dependOn(set_assemble_step);
        }
        images_of[idx] = images;
    }
    if (!selected_found) std.debug.panic("unknown -Dtarget-model='{s}' (expected one of: toy, expert_probe, inkling_first_layer, inkling2_mini, qwen4_first_layer, qwen4_35b_a3b, qwen4_mtp)", .{target_model});
    const ptx_toy = ptx_of[0];
    const ptx_expert_probe = ptx_of[1];
    const images_first_layer = images_of[2];
    const images_model = images_of[3];
    const images_qwen4_first_layer = images_of[4];
    const images_qwen4_model = images_of[5];
    const images_qwen4_mtp = images_of[6];
    const images_qwen4_prefill = images_of[7];
    const images_qwen4_mtp_prefill = images_of[8];

    // Ephemeral ViT vision encoder kernels (`src/vision/kernels.zig`, #67).
    const vision_kernels_mod = b.createModule(.{
        .root_source_file = b.path("src/vision/kernels.zig"),
        .target = gpu_target,
        .optimize = .ReleaseFast,
    });
    const vision_kernels_obj = b.addObject(.{ .name = "kernels_vision", .root_module = vision_kernels_mod });
    const vision_ptx = vision_kernels_obj.getEmittedAsm();
    const vision_ptxas = b.addSystemCommand(&.{ "ptxas", "--gpu-name", "sm_86", "-O3" });
    vision_ptxas.addFileArg(vision_ptx);
    vision_ptxas.addArg("-o");
    const vision_cubin = vision_ptxas.addOutputFileArg("kernels_vision.cubin");
    all_kernels_step.dependOn(&vision_kernels_obj.step);
    if (has_ptxas) all_kernels_step.dependOn(&vision_ptxas.step);
    const vision_image = if (use_cubin) vision_cubin else vision_ptx;

    // Ephemeral DiT image generation kernels (`src/image_gen/kernels.zig`, #83).
    const image_gen_kernels_mod = b.createModule(.{
        .root_source_file = b.path("src/image_gen/kernels.zig"),
        .target = gpu_target,
        .optimize = .ReleaseFast,
    });
    const image_gen_kernels_obj = b.addObject(.{ .name = "kernels_image_gen", .root_module = image_gen_kernels_mod });
    const image_gen_ptx = image_gen_kernels_obj.getEmittedAsm();
    const image_gen_ptxas = b.addSystemCommand(&.{ "ptxas", "--gpu-name", "sm_86", "-O3" });
    image_gen_ptxas.addFileArg(image_gen_ptx);
    image_gen_ptxas.addArg("-o");
    const image_gen_cubin = image_gen_ptxas.addOutputFileArg("kernels_image_gen.cubin");
    all_kernels_step.dependOn(&image_gen_kernels_obj.step);
    if (has_ptxas) all_kernels_step.dependOn(&image_gen_ptxas.step);
    const image_gen_image = if (use_cubin) image_gen_cubin else image_gen_ptx;

    // Audio decision kernels (`Qwen-Audio-3.1-Jev-Tiny`, `src/audio/jev/kernels.zig`, #87).
    const jev_kernels_mod = b.createModule(.{
        .root_source_file = b.path("src/audio/jev/kernels.zig"),
        .target = gpu_target,
        .optimize = .ReleaseFast,
    });
    const jev_kernels_obj = b.addObject(.{ .name = "kernels_jev", .root_module = jev_kernels_mod });
    const jev_ptx = jev_kernels_obj.getEmittedAsm();
    const jev_ptxas = b.addSystemCommand(&.{ "ptxas", "--gpu-name", "sm_86", "-O3" });
    jev_ptxas.addFileArg(jev_ptx);
    jev_ptxas.addArg("-o");
    const jev_cubin = jev_ptxas.addOutputFileArg("kernels_jev.cubin");
    all_kernels_step.dependOn(&jev_kernels_obj.step);
    if (has_ptxas) all_kernels_step.dependOn(&jev_ptxas.step);
    const jev_image = if (use_cubin) jev_cubin else jev_ptx;

    // ---- Host modules --------------------------------------------------------
    const weights_mod = b.createModule(.{
        .root_source_file = b.path("src/weights/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    weights_mod.addImport("quant", quant.module(b, &cache));
    weights_mod.addImport("model", model.module(b, &cache));

    const cuda_mod = b.createModule(.{
        .root_source_file = b.path("src/cuda/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    // Not through pkg-config: cuda.pc points at the toolkit's stub library and
    // would put its directory in RUNPATH. Link the driver's own libcuda.
    cuda_mod.linkSystemLibrary("cuda", .{ .use_pkg_config = .no });

    const engine_mod = b.createModule(.{
        .root_source_file = b.path("src/engine/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    engine_mod.addImport("cuda", cuda_mod);
    engine_mod.addImport("runtime", runtime.module(b, &cache));

    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/bench/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    bench_mod.addImport("cuda", cuda_mod);
    bench_mod.addImport("runtime", runtime.module(b, &cache));

    const validate_mod = b.createModule(.{
        .root_source_file = b.path("src/validate/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const lib_mod = b.addModule("neutrino", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const tokenizer_mod = b.createModule(.{
        .root_source_file = b.path("src/tokenizer/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "weights", .module = weights_mod }},
    });
    const vision_mod = b.createModule(.{
        .root_source_file = b.path("src/vision/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "weights", .module = weights_mod },
        },
    });
    const image_gen_mod = b.createModule(.{
        .root_source_file = b.path("src/image_gen/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "weights", .module = weights_mod },
            .{ .name = "tokenizer", .module = tokenizer_mod },
            .{ .name = "vision", .module = vision_mod },
        },
    });
    const audio_mod = b.createModule(.{
        .root_source_file = b.path("src/audio/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "weights", .module = weights_mod },
            .{ .name = "quant", .module = quant.module(b, &cache) },
            .{ .name = "tokenizer", .module = tokenizer_mod },
        },
    });
    const serve_mod = b.createModule(.{
        .root_source_file = b.path("src/serve/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "engine", .module = engine_mod },
            .{ .name = "weights", .module = weights_mod },
            .{ .name = "tokenizer", .module = tokenizer_mod },
            .{ .name = "vision", .module = vision_mod },
            .{ .name = "image_gen", .module = image_gen_mod },
            .{ .name = "audio", .module = audio_mod },
            .{ .name = "quant", .module = quant.module(b, &cache) },
            .{ .name = "runtime", .module = runtime.module(b, &cache) },
            .{ .name = "models", .module = models.module(b, &cache) },
        },
    });

    for (shared_modules) |s| lib_mod.addImport(s.name, s.module(b, &cache));
    lib_mod.addImport("weights", weights_mod);
    lib_mod.addImport("tokenizer", tokenizer_mod);
    lib_mod.addImport("cuda", cuda_mod);
    lib_mod.addImport("engine", engine_mod);
    lib_mod.addImport("bench", bench_mod);
    lib_mod.addImport("validate", validate_mod);
    lib_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx_toy });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "neutrino", .module = lib_mod }},
    });
    exe_mod.addOptions("build_options", build_options);
    const exe = b.addExecutable(.{
        .name = "neutrino",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const run_step = b.step("run", "Run neutrino");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    // ---- Tools -----------------------------------------------------------------
    // Separate executable: it must build before any profile exists, so it cannot
    // depend on the model descriptions that import profiles.
    const gen_profile = b.addExecutable(.{
        .name = "gen-profile",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/gen_profile.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "quant", .module = quant.module(b, &cache) },
                .{ .name = "model", .module = model.module(b, &cache) },
                .{ .name = "weights", .module = weights_mod },
            },
        }),
    });
    const profile_step = b.step("profile", "Generate a quantisation profile: -- <file.gguf> [out.zon]");
    const profile_cmd = b.addRunArtifact(gen_profile);
    profile_cmd.addPassthruArgs();
    profile_step.dependOn(&profile_cmd.step);

    // ---- Tests -----------------------------------------------------------------
    // `test` never touches the GPU: it is what the pre-commit hook runs.
    const test_step = b.step("test", "Run CPU unit tests");
    // Each area also gets its own step (`test-quant`, `test-weights`, ...), so
    // one area can be tested while another is being edited.
    for (shared_modules) |s| {
        const run = b.addRunArtifact(b.addTest(.{ .name = s.name, .root_module = s.testModule(b, &cache, target) }));
        b.step(b.fmt("test-{s}", .{s.name}), b.fmt("Run the {s} unit tests", .{s.name})).dependOn(&run.step);
        test_step.dependOn(&run.step);
    }
    const HostTest = struct { name: []const u8, module: *std.Build.Module };
    for ([_]HostTest{
        .{ .name = "weights", .module = weights_mod },
        .{ .name = "tokenizer", .module = tokenizer_mod },
        .{ .name = "vision", .module = vision_mod },
        .{ .name = "image-gen", .module = image_gen_mod },
        .{ .name = "audio", .module = audio_mod },
        .{ .name = "serve", .module = serve_mod },
        .{ .name = "cuda", .module = cuda_mod },
        .{ .name = "validate", .module = validate_mod },
        .{ .name = "cli", .module = exe.root_module },
    }) |h| {
        const run = b.addRunArtifact(b.addTest(.{ .name = h.name, .root_module = h.module }));
        b.step(b.fmt("test-{s}", .{h.name}), b.fmt("Run the {s} unit tests", .{h.name})).dependOn(&run.step);
        test_step.dependOn(&run.step);
    }
    // Compiling the selected target's kernels is part of `zig build test`: a
    // kernel that no longer builds must block a commit. Use `test-all-kernels`
    // (or `-Dtarget-model=inkling2_mini`) to also compile/assemble Inkling.
    for (selected_kernel_objects[0..selected_kernel_count]) |kernels| test_step.dependOn(&kernels.step);
    if (has_ptxas) test_step.dependOn(assemble_step);

    // Standalone GPU parity harnesses for `src/image_gen/` (`#83`).
    const ImageGenHarness = struct { name: []const u8, step: []const u8, path: []const u8, about: []const u8 };
    for ([_]ImageGenHarness{
        .{
            .name = "qwen-image21-lot1",
            .step = "test-image-gen-lot1",
            .path = "tests/qwen_image21_lot1.zig",
            .about = "Validate ConvRot-256 IMMA.16832 and pure INT8 FlashAttention against ComfyUI (GPU)",
        },
        .{
            .name = "qwen-image21-vae",
            .step = "test-image-gen-vae",
            .path = "tests/qwen_image21_vae.zig",
            .about = "Validate ephemeral Qwen-Image-2.1 RGBA VAE decode/encode against ComfyUI (GPU)",
        },
        .{
            .name = "qwen-image21-dit",
            .step = "test-image-gen-dit",
            .path = "tests/qwen_image21_dit.zig",
            .about = "Validate ephemeral Qwen-Image-2.1 32L DiT (T2I + Edit + Prefix KV Cache) against ComfyUI (GPU)",
        },
        .{
            .name = "qwen-image21-e2e",
            .step = "test-image-gen-e2e",
            .path = "tests/qwen_image21_e2e.zig",
            .about = "Validate Qwen3-VL 8B parity + full ephemeral 1024x1024 Qwen-Image-2.1 Turbo E2E pipeline (GPU)",
        },
        .{
            .name = "ideogram46",
            .step = "test-ideogram46",
            .path = "tests/ideogram46_test.zig",
            .about = "Validate Ideogram 4.6 TE 13-tap, Flux2 VAE, FA256, and DiT against ComfyUI (GPU)",
        },
    }) |ih| {
        const mod = b.createModule(.{
            .root_source_file = b.path(ih.path),
            .target = target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "cuda", .module = cuda_mod },
                .{ .name = "image_gen", .module = image_gen_mod },
                .{ .name = "tokenizer", .module = tokenizer_mod },
            },
        });
        mod.addAnonymousImport("image_gen_kernel_image", .{ .root_source_file = image_gen_image });
        const run = b.addRunArtifact(b.addTest(.{ .name = ih.name, .root_module = mod }));
        run.has_side_effects = true;
        b.step(ih.step, ih.about).dependOn(&run.step);
    }

    // Standalone GPU parity harness for `Qwen-Audio-3.1-Jev-Tiny` (`#87`).
    {
        const jev_test_mod = b.createModule(.{
            .root_source_file = b.path("tests/jev_test.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "cuda", .module = cuda_mod },
                .{ .name = "audio", .module = audio_mod },
            },
        });
        jev_test_mod.addAnonymousImport("jev_kernel_image", .{ .root_source_file = jev_image });
        const jev_run = b.addRunArtifact(b.addTest(.{ .name = "jev-test", .root_module = jev_test_mod }));
        jev_run.has_side_effects = true;
        b.step("test-jev", "Validate Qwen-Audio-3.1-Jev-Tiny mel, audio encoder, and Mood/EOU/Barge-in on GPU (#87)").dependOn(&jev_run.step);
    }

    // `test-gpu` runs on the card. Machine safety (AGENTS.md) applies.
    const gpu_tests_mod = b.createModule(.{
        .root_source_file = b.path("src/cuda/smoke.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "cuda", .module = cuda_mod }},
    });
    gpu_tests_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx_toy });
    const test_gpu_step = b.step("test-gpu", "Run tests that need the GPU");
    test_gpu_step.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "gpu", .root_module = gpu_tests_mod })).step);

    const levels_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_levels.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "engine", .module = engine_mod },
            .{ .name = "runtime", .module = runtime.module(b, &cache) },
            .{ .name = "models", .module = models.module(b, &cache) },
        },
    });
    levels_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx_toy });
    const levels_test = b.addTest(.{ .name = "gpu-levels", .root_module = levels_mod });
    test_gpu_step.dependOn(&b.addRunArtifact(levels_test).step);
    // The GPU tests must keep compiling even where they cannot run.
    test_step.dependOn(&levels_test.step);

    const barrier_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_barrier.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "runtime", .module = runtime.module(b, &cache) },
        },
    });
    barrier_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx_toy });
    const barrier_test = b.addTest(.{ .name = "gpu-barrier", .root_module = barrier_mod });
    const barrier_run = b.addRunArtifact(barrier_test);
    barrier_run.has_side_effects = true;
    b.step("test-barrier", "Stress test of the grid barrier on the card").dependOn(&barrier_run.step);
    test_gpu_step.dependOn(&barrier_run.step);
    test_step.dependOn(&barrier_test.step);

    // `test-ref` needs the model file, the reference dumps and the GPU.
    const home = b.graph.environ_map.get("HOME") orelse "";
    const ref_options = b.addOptions();
    ref_options.addOption([]const u8, "model_path", b.option([]const u8, "model", "Weights file for test-ref") orelse
        b.fmt("{s}/.local/share/llamacpp-models/inkling-2-mini-UD-IQ4_XS.gguf", .{home}));
    ref_options.addOption([]const u8, "ref_dir", b.option([]const u8, "ref", "Reference dumps for test-ref") orelse
        b.fmt("{s}/.local/share/neutrino/ref/inkling2_mini_ud_iq4_xs", .{home}));
    const ref_mod = b.createModule(.{
        .root_source_file = b.path("tests/ref_experts.zig"),
        .target = target,
        // The CPU twin runs tens of millions of multiply-adds per position.
        .optimize = .ReleaseSafe,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "engine", .module = engine_mod },
            .{ .name = "weights", .module = weights_mod },
            .{ .name = "validate", .module = validate_mod },
            .{ .name = "quant", .module = quant.module(b, &cache) },
            .{ .name = "runtime", .module = runtime.module(b, &cache) },
            .{ .name = "models", .module = models.module(b, &cache) },
        },
    });
    ref_mod.addOptions("ref_options", ref_options);
    ref_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx_expert_probe });
    const ref_test = b.addTest(.{ .name = "ref-experts", .root_module = ref_mod });
    const test_ref_step = b.step("test-ref", "Run Inkling tests against the real weights and the reference dumps (GPU)");
    test_ref_step.dependOn(&b.addRunArtifact(ref_test).step);
    if (std.mem.eql(u8, target_model, "inkling2_mini")) test_step.dependOn(&ref_test.step);

    // The same harness on the first layer (quick) and on the whole model
    // (17 GiB of weights, minutes of CPU twin).
    const Harness = struct { name: []const u8, step: []const u8, about: []const u8, model: []const u8, images: []const std.Build.LazyPath, in_test_ref: bool };
    for ([_]Harness{
        .{ .name = "ref-layer", .step = "test-layer", .about = "Inkling first layer against the reference dumps (GPU)", .model = "inkling_first_layer", .images = images_first_layer, .in_test_ref = true },
        .{ .name = "ref-model", .step = "test-inkling", .about = "Whole Inkling model against the reference dumps (GPU, 17.5 GiB)", .model = "inkling2_mini", .images = images_model, .in_test_ref = false },
        .{ .name = "qwen4-layer", .step = "test-qwen4-layer", .about = "Qwen4 first layer (blk.0) against the reference dumps", .model = "qwen4_first_layer", .images = images_qwen4_first_layer, .in_test_ref = false },
        .{ .name = "qwen4-model", .step = "test-qwen4", .about = "Whole Qwen4-35B-A3B model against the reference dumps", .model = "qwen4_35b_a3b", .images = images_qwen4_model, .in_test_ref = false },
    }) |harness| {
        const harness_options = b.addOptions();
        harness_options.addOption([]const u8, "model", harness.model);
        harness_options.addOption(bool, "gpu", b.option(bool, b.fmt("{s}-gpu", .{harness.name}), "Run the GPU part of the harness") orelse true);
        harness_options.addOption(u32, "positions", b.option(u32, b.fmt("{s}-positions", .{harness.name}), "Positions of the prompt to run") orelse 8);
        harness_options.addOption([]const u8, "prompt", b.option([]const u8, b.fmt("{s}-prompt", .{harness.name}), "Reference prompt to run (p1 to p4, long1)") orelse "p1");
        harness_options.addOption([]const u8, "ref_kind", b.option([]const u8, b.fmt("{s}-ref-kind", .{harness.name}), "Reference dump subdirectory (cuda_unfused, cuda, cpu)") orelse "cuda_unfused");
        harness_options.addOption(bool, "profile", b.option(bool, b.fmt("{s}-profile", .{harness.name}), "Time every operation of a token step on the GPU") orelse false);
        harness_options.addOption(u32, "profile_context", b.option(u32, b.fmt("{s}-profile-context", .{harness.name}), "Position at which operations are timed") orelse 1024);
        harness_options.addOption(bool, "edges", b.option(bool, b.fmt("{s}-edges", .{harness.name}), "Also run a few tokens around the positions where the window fills, the ring wraps and the context ends") orelse false);
        harness_options.addOption(bool, "trace", b.option(bool, b.fmt("{s}-trace", .{harness.name}), "Print the KL of every position (GPU alone)") orelse false);
        harness_options.addOption(bool, "fused", b.option(bool, b.fmt("{s}-fused", .{harness.name}), "Decode with the fused plan (GPU alone)") orelse false);
        harness_options.addOption(bool, "nll", b.option(bool, b.fmt("{s}-nll", .{harness.name}), "Print the negative log-likelihood of each next token and the perplexity of the prompt (GPU alone); the host work is inside the timed decode") orelse false);
        harness_options.addOption(u32, "sequence_lanes", b.option(u32, b.fmt("{s}-sequence-lanes", .{harness.name}), "Threads per CTA of the sequence kernels") orelse 32);
        harness_options.addOption(u32, "rows", b.option(u32, b.fmt("{s}-rows", .{harness.name}), "After the decode, run the same tokens again this many rows per step and compare the logits and the state with the single steps (GPU alone; needs -Dmax-rows)") orelse 1);
        harness_options.addOption(bool, "drafts", b.option(bool, b.fmt("{s}-drafts", .{harness.name}), "With -D...-rows: decode the prompt again by passes of one sure row and drafts that are right a given share of the time, keeping the rows up to the first wrong draft; the kept logits must be those of the single steps") orelse false);
        harness_options.addOption(bool, "twin", b.option(bool, b.fmt("{s}-twin", .{harness.name}), "Run the CPU twin; without it, only the logits of the GPU are checked") orelse true);
        const harness_mod = b.createModule(.{
            .root_source_file = b.path("tests/ref_layer.zig"),
            .target = target,
            // The CPU twin of the whole model is tens of seconds per token:
            // optimised, but with safety checks. The twin is the definition
            // the kernels are compared with bit for bit, and kernels have no
            // checks: an integer overflow must stop the twin, not give both
            // the same wrong value (it did, see architecture.md section 16).
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "cuda", .module = cuda_mod },
                .{ .name = "engine", .module = engine_mod },
                .{ .name = "weights", .module = weights_mod },
                .{ .name = "validate", .module = validate_mod },
                .{ .name = "runtime", .module = runtime.module(b, &cache) },
                .{ .name = "models", .module = models.module(b, &cache) },
            },
        });
        harness_mod.addOptions("ref_options", ref_options);
        harness_mod.addOptions("harness_options", harness_options);
        harness_mod.addImport("kernel_images", imagesModule(b, harness.model, harness.images));
        const harness_test = b.addTest(.{ .name = harness.name, .root_module = harness_mod });
        // A harness runs on the card and prints what it measured there
        // (fingerprints, times): a cached pass prints nothing and checks
        // nothing, so its run is never taken from the cache.
        const harness_run = b.addRunArtifact(harness_test);
        harness_run.has_side_effects = true;
        b.step(harness.step, harness.about).dependOn(&harness_run.step);
        if (harness.in_test_ref) test_ref_step.dependOn(&harness_run.step);
        // Keep the Inkling first-layer harness compiling when Inkling is the
        // selected target (building it triggers Inkling's cubin/PTX).
        if (harness.in_test_ref and std.mem.eql(u8, target_model, "inkling2_mini")) test_step.dependOn(&harness_test.step);
    }

    // Qwen4-35B-A3B GPU harnesses, tokenizer test, QSA tracer, and HTTP/SSE server.
    {
        const mtp_options = b.addOptions();
        mtp_options.addOption([]const u8, "prompt", b.option([]const u8, "mtp-prompt", "Reference prompt to seed MTP speculative decoding (p1..p4, long1)") orelse "long1");
        mtp_options.addOption(u32, "prefill", b.option(u32, "mtp-prefill", "Prompt tokens to prefill before greedy generation") orelse 256);
        mtp_options.addOption(u32, "gen", b.option(u32, "mtp-gen", "Greedy tokens to generate and verify losslessly") orelse 128);
        mtp_options.addOption([]const u8, "ple", b.option([]const u8, "mtp-ple", "Host PLE Shard 2 backend: mmap (default), prefetch (MADV_WILLNEED), or direct (0-RAM O_DIRECT + io_uring QD=16)") orelse prof.mtp_ple orelse "mmap");

        const enable_stt = b.option(bool, "enable-stt", "Compile native NVPTX STT backend into neutrino-serve (#72, #73)") orelse prof.enable_stt orelse false;
        const enable_tts = b.option(bool, "enable-tts", "Compile native NVPTX TTS backend into neutrino-serve (#72, #74)") orelse prof.enable_tts orelse false;
        const audio_artifacts = audio_build.configure(b, target, gpu_target, has_ptxas, use_cubin, enable_stt, enable_tts, cuda_mod, audio_mod);
        if (audio_artifacts.assemble_stt_step) |stt_step| {
            test_step.dependOn(stt_step);
        }
        if (audio_artifacts.assemble_tts_step) |tts_step| {
            test_step.dependOn(tts_step);
        }
        const serve_options = b.addOptions();
        serve_options.addOption(bool, "enable_stt", enable_stt);
        serve_options.addOption(bool, "enable_tts", enable_tts);
        serve_options.addOption([]const u8, "default_model_path", b.fmt(
            "{s}/.local/share/llamacpp-models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            .{home},
        ));
        serve_options.addOption([]const u8, "default_mmproj_path", b.fmt(
            "{s}/.local/share/llamacpp-models/Qwen4-35B-A3B-mmproj-BF16.gguf",
            .{home},
        ));

        const qwen4_main_imgs = imagesModule(b, "qwen4_35b_a3b", images_qwen4_model);
        const qwen4_mtp_imgs = imagesModule(b, "qwen4_mtp", images_qwen4_mtp);
        const qwen4_prefill_imgs = imagesModule(b, "qwen4_prefill", images_qwen4_prefill);
        const qwen4_mtp_prefill_imgs = imagesModule(b, "qwen4_mtp_prefill", images_qwen4_mtp_prefill);

        const Qwen4TestSpec = struct {
            name: []const u8,
            step: []const u8,
            about: []const u8,
            src: []const u8,
            imports: []const std.Build.Module.Import,
            has_ref: bool = true,
            has_mtp_opts: bool = false,
            has_serve_opts: bool = false,
            img_main: bool = true,
            img_mtp: bool = false,
            img_prefill: bool = false,
            img_mtp_prefill: bool = false,
            img_vision: bool = false,
            side_effects: bool = true,
        };
        const rt_mod = runtime.module(b, &cache);
        const md_mod = models.module(b, &cache);
        const core_imports = [_]std.Build.Module.Import{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "runtime", .module = rt_mod },
            .{ .name = "engine", .module = engine_mod },
            .{ .name = "weights", .module = weights_mod },
            .{ .name = "validate", .module = validate_mod },
            .{ .name = "models", .module = md_mod },
        };
        for ([_]Qwen4TestSpec{
            .{
                .name = "qwen4-mtp",
                .step = "test-qwen4-mtp",
                .about = "Verify and benchmark Qwen4 native MTP (blk.40) lossless speculative decoding (GPU)",
                .src = "tests/qwen4_mtp.zig",
                .imports = &core_imports,
                .has_mtp_opts = true,
                .img_mtp = true,
            },
            .{
                .name = "qwen4-prefill",
                .step = "test-qwen4-prefill",
                .about = "Verify and benchmark Qwen4 batched prefill (GPU)",
                .src = "tests/qwen4_prefill.zig",
                .imports = &core_imports,
                .img_mtp = true,
                .img_prefill = true,
                .img_mtp_prefill = true,
            },
            .{
                .name = "qwen4-kv2tier",
                .step = "test-qwen4-kv2tier",
                .about = "Verify 2-tier KV bit-exactness and benchmark 256k-1M decode (GPU)",
                .src = "tests/qwen4_kv2tier.zig",
                .imports = &core_imports,
            },
            .{
                .name = "qwen4-multiclient",
                .step = "test-qwen4-multiclient",
                .about = "Verify paged multi-client 1M ctx bit-exactness and free fork (GPU)",
                .src = "tests/qwen4_multiclient.zig",
                .imports = &(core_imports ++ [_]std.Build.Module.Import{
                    .{ .name = "model", .module = model.module(b, &cache) },
                    .{ .name = "blocks", .module = blocks.module(b, &cache) },
                }),
                .img_prefill = true,
            },
            .{
                .name = "qwen4-scheduler",
                .step = "test-qwen4-scheduler",
                .about = "Verify continuous batching scheduler (12 clients, CoW radix, swapOut, solo MTP) on GPU",
                .src = "tests/qwen4_scheduler.zig",
                .imports = &.{
                    .{ .name = "models", .module = md_mod },
                    .{ .name = "validate", .module = validate_mod },
                    .{ .name = "serve", .module = serve_mod },
                },
                .img_mtp = true,
                .img_prefill = true,
            },
            .{
                .name = "qwen4-moe-trace",
                .step = "test-qwen4-moe-trace",
                .about = "Capture 2048-token Qwen4 MoE routing trace for #22 cache simulation (GPU)",
                .src = "tests/qwen4_moe_trace.zig",
                .imports = &core_imports,
            },
            .{
                .name = "qwen4-elastic",
                .step = "test-qwen4-elastic",
                .about = "Verify dynamic elastic MoE VRAM shrink/grow bit-exactness and speed (GPU)",
                .src = "tests/qwen4_elastic.zig",
                .imports = &.{
                    .{ .name = "cuda", .module = cuda_mod },
                    .{ .name = "models", .module = md_mod },
                    .{ .name = "validate", .module = validate_mod },
                    .{ .name = "serve", .module = serve_mod },
                },
                .img_prefill = true,
            },
            .{
                .name = "qwen4-vision",
                .step = "test-qwen4-vision",
                .about = "Validate Qwen4 ephemeral vision encoder + multimodal prefill/decode against llama.cpp (GPU)",
                .src = "tests/qwen4_vision.zig",
                .imports = &(core_imports ++ [_]std.Build.Module.Import{
                    .{ .name = "vision", .module = vision_mod },
                    .{ .name = "serve", .module = serve_mod },
                    .{ .name = "tokenizer", .module = tokenizer_mod },
                }),
                .img_prefill = true,
                .img_vision = true,
            },
            .{
                .name = "qwen4-tokenizer",
                .step = "test-qwen4-tokenizer",
                .about = "Validate GGUF BPE tokenizer round-trip against llama.cpp Qwen4 reference tokens",
                .src = "tests/tokenizer_qwen4.zig",
                .imports = &.{
                    .{ .name = "weights", .module = weights_mod },
                    .{ .name = "tokenizer", .module = tokenizer_mod },
                    .{ .name = "validate", .module = validate_mod },
                },
                .img_main = false,
                .side_effects = false,
            },
            .{
                .name = "qwen4-prefix-cache",
                .step = "test-qwen4-prefix-cache",
                .about = "Verify exact hybrid prefix caching and TTFT speedup (GPU)",
                .src = "tests/qwen4_prefix_cache.zig",
                .imports = &.{.{ .name = "serve", .module = serve_mod }},
                .has_ref = false,
                .has_serve_opts = true,
                .img_mtp = true,
                .img_prefill = true,
            },
        }) |spec| {
            const mod = b.createModule(.{
                .root_source_file = b.path(spec.src),
                .target = target,
                .optimize = .ReleaseSafe,
                .imports = spec.imports,
            });
            if (spec.has_ref) mod.addOptions("ref_options", ref_options);
            if (spec.has_mtp_opts) mod.addOptions("mtp_options", mtp_options);
            if (spec.has_serve_opts) mod.addOptions("serve_options", serve_options);
            if (spec.img_vision) mod.addAnonymousImport("vision_kernel_image", .{ .root_source_file = vision_image });
            if (spec.img_main) mod.addImport("main_images", qwen4_main_imgs);
            if (spec.img_mtp) mod.addImport("mtp_images", qwen4_mtp_imgs);
            if (spec.img_prefill) mod.addImport("prefill_images", qwen4_prefill_imgs);
            if (spec.img_mtp_prefill) mod.addImport("mtp_prefill_images", qwen4_mtp_prefill_imgs);
            const run = b.addRunArtifact(b.addTest(.{ .name = spec.name, .root_module = mod }));
            if (spec.side_effects) run.has_side_effects = true;
            b.step(spec.step, spec.about).dependOn(&run.step);
        }

        // OpenAI-compatible HTTP/SSE server for Qwen4-35B-A3B + native MTP (`blk.40`).
        const strip_host = b.option(bool, "strip", "Strip debug info from neutrino-serve (~10s faster ReleaseSafe host builds, #64)") orelse false;
        const serve_exe_mod = b.createModule(.{
            .root_source_file = b.path("src/serve/main.zig"),
            .target = target,
            .optimize = serve_optimize,
            .strip = if (strip_host) true else null,
            .imports = &.{
                .{ .name = "serve", .module = serve_mod },
                .{ .name = "tokenizer", .module = tokenizer_mod },
                .{ .name = "weights", .module = weights_mod },
                .{ .name = "vision", .module = vision_mod },
                .{ .name = "image_gen", .module = image_gen_mod },
                .{ .name = "audio", .module = audio_mod },
            },
        });
        serve_exe_mod.addOptions("serve_options", serve_options);
        serve_exe_mod.addAnonymousImport("vision_kernel_image", .{ .root_source_file = vision_image });
        serve_exe_mod.addAnonymousImport("image_gen_kernel_image", .{ .root_source_file = image_gen_image });
        serve_exe_mod.addAnonymousImport("jev_kernel_image", .{ .root_source_file = jev_image });
        if (audio_artifacts.stt_image) |stt_img| {
            serve_exe_mod.addAnonymousImport("stt_kernel_image", .{ .root_source_file = stt_img });
        }
        if (audio_artifacts.tts_image) |tts_img| {
            serve_exe_mod.addAnonymousImport("tts_kernel_image", .{ .root_source_file = tts_img });
        }
        serve_exe_mod.addImport("main_images", qwen4_main_imgs);
        serve_exe_mod.addImport("mtp_images", qwen4_mtp_imgs);
        serve_exe_mod.addImport("prefill_images", qwen4_prefill_imgs);
        // Multi-client builds use `ContinuousScheduler` and never run `qwen4_mtp_prefill`;
        // skipping its NVPTX/ptxas module avoids unnecessary kernel compilation (#63).
        if (!is_multi_client) {
            serve_exe_mod.addImport("mtp_prefill_images", qwen4_mtp_prefill_imgs);
        }
        const serve_exe = b.addExecutable(.{
            .name = "neutrino-serve",
            .root_module = serve_exe_mod,
        });
        const install_serve = b.addInstallArtifact(serve_exe, .{});
        b.step("build-serve", "Build and install zig-out/bin/neutrino-serve (Qwen4 + MTP HTTP server)").dependOn(&install_serve.step);
        const serve_run = b.addRunArtifact(serve_exe);
        serve_run.step.dependOn(&install_serve.step);
        serve_run.addPassthruArgs();
        serve_run.has_side_effects = true;
        b.step("serve", "Run the OpenAI-compatible HTTP server (default port 8081)").dependOn(&serve_run.step);

        // QSA sparse block access-pattern tracer (#6).
        const trace_qsa_mod = b.createModule(.{
            .root_source_file = b.path("tests/qwen4_qsa_trace.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "cuda", .module = cuda_mod },
                .{ .name = "models", .module = md_mod },
                .{ .name = "serve", .module = serve_mod },
                .{ .name = "tokenizer", .module = tokenizer_mod },
            },
        });
        trace_qsa_mod.addOptions("serve_options", serve_options);
        trace_qsa_mod.addImport("main_images", qwen4_main_imgs);
        trace_qsa_mod.addImport("mtp_images", qwen4_mtp_imgs);
        trace_qsa_mod.addImport("prefill_images", qwen4_prefill_imgs);
        const trace_qsa_run = b.addRunArtifact(b.addExecutable(.{ .name = "trace-qsa", .root_module = trace_qsa_mod }));
        trace_qsa_run.addPassthruArgs();
        trace_qsa_run.has_side_effects = true;
        b.step("trace-qsa", "Capture QSA top-512 block access trace on GPU (#6)").dependOn(&trace_qsa_run.step);
    }

    // ---- Formatting and lint ---------------------------------------------------
    // `zig build fmt` rewrites the sources in place; `zig build lint` only
    // reports (formatting is checked there by the `require_fmt` rule).
    const fmt_step = b.step("fmt", "Format sources in place");
    fmt_step.dependOn(&b.addFmt(.{
        .paths = &.{ b.path("build.zig"), b.path("build.zig.zon"), b.path("build"), b.path("profiles"), b.path("src"), b.path("tools"), b.path("tests") },
    }).step);

    const lint_step = b.step("lint", "Lint sources (zlinter)");
    lint_step.dependOn(lint: {
        var lint = zlinter.builder(b, .{});
        lint.addPaths(.{ .exclude_dirs = &.{b.path(".worktrees")} });
        lint.addRule(.{ .builtin = .require_fmt }, .{});
        lint.addRule(.{ .builtin = .build_zig_zon }, .{});
        lint.addRule(.{ .builtin = .field_naming }, .{
            .struct_field_min_len = .off,
            .enum_field_min_len = .off,
            .union_field_min_len = .off,
        });
        lint.addRule(.{ .builtin = .declaration_naming }, .{
            .decl_name_min_len = .off,
        });
        lint.addRule(.{ .builtin = .function_naming }, .{});
        lint.addRule(.{ .builtin = .file_naming }, .{});
        lint.addRule(.{ .builtin = .no_unused }, .{});
        lint.addRule(.{ .builtin = .no_deprecated }, .{});
        lint.addRule(.{ .builtin = .no_swallow_error }, .{});
        lint.addRule(.{ .builtin = .no_orelse_unreachable }, .{});
        lint.addRule(.{ .builtin = .no_empty_block }, .{});
        lint.addRule(.{ .builtin = .no_comment_out_code }, .{});
        lint.addRule(.{ .builtin = .require_exhaustive_enum_switch }, .{});
        lint.addRule(.{ .builtin = .no_inferred_error_unions }, .{});
        lint.addRule(.{ .builtin = .require_doc_comment }, .{});
        // Deliberately off: GPU kernels legitimately use globals in
        // addrspace(.shared) (no_global_vars), uninitialised scratch buffers
        // (no_unsafe_undefined) and long launch signatures (max_positional_args).
        break :lint lint.build();
    });
}
