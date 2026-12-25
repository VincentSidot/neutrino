const std = @import("std");
const profiles = @import("build/profiles.zig");
const nvptx = @import("build/nvptx.zig");
const harnesses = @import("build/harnesses.zig");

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

    fn addPlanOptions(self: *const Shared, mod: *std.Build.Module, cache: *Cache) void {
        if (std.mem.eql(u8, self.name, "quant") or std.mem.eql(u8, self.name, "model") or std.mem.eql(u8, self.name, "runtime")) {
            mod.addImport(plan_options_name, cache.get(plan_options_name).?);
        }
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

const quant: Shared = .{ .name = "quant", .path = "src/quant/root.zig" };
const model: Shared = .{ .name = "model", .path = "src/model/root.zig", .deps = &.{&quant} };
const mathx: Shared = .{ .name = "mathx", .path = "src/mathx/root.zig" };
const runtime: Shared = .{ .name = "runtime", .path = "src/runtime/root.zig", .deps = &.{ &quant, &model } };
const blocks: Shared = .{ .name = "blocks", .path = "src/blocks/root.zig", .deps = &.{ &quant, &model, &mathx } };
const models: Shared = .{ .name = "models", .path = "src/models/root.zig", .deps = &.{ &quant, &model, &blocks, &runtime } };
const shared_modules = [_]*const Shared{ &quant, &mathx, &model, &runtime, &blocks, &models };

/// Build graph. Steps: run, test, test-all-kernels, test-gpu, test-ref, profile,
/// profiles, ptx, sass, assemble, build-serve, serve, fmt, lint.
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const profile_arg = b.option([]const u8, "profile", "Load build options from profiles/<name>.zon (or a .zon path); explicit -D flags override the profile");
    const prof: profiles.BuildProfile = if (profile_arg) |arg| profiles.load(b, arg) else .{};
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
    plan_options.addOption(bool, "moe_g8i8", b.option(bool, "moe-g8i8", "Use Gauss8D-i8-63 (2.0625 bpw) Ampere-native MoE routed experts for Qwen4-35B-A3B") orelse prof.moe_g8i8 orelse false);
    cache.put(plan_options_name, plan_options.createModule()) catch @panic("OOM");

    const profiles_cmd = b.addSystemCommand(&.{ "printf", "%s", profiles.formatListing(b) });
    profiles_cmd.has_side_effects = true;
    b.step("profiles", "List available build profiles in profiles/*.zon").dependOn(&profiles_cmd.step);

    const build_options = b.addOptions();
    build_options.addOption([]const u8, "target_model", target_model);

    // ---- Device code: Zig -> PTX -> cubin -----------------------------------
    const gpu_target = b.resolveTargetQuery(.{
        .cpu_arch = .nvptx64,
        .os_tag = .cuda,
        .cpu_model = .{ .explicit = &std.Target.nvptx.cpu.sm_86 },
    });
    const has_ptxas = b.findProgram(.{ .names = &.{"ptxas"} }) != null;
    const use_cubin = b.option(bool, "cubin", "Embed kernels assembled by ptxas instead of PTX (default: when ptxas is installed)") orelse has_ptxas;
    const kernel_lines = b.option(bool, "kernel-lines", "Keep source line directives in the kernels' PTX (for `zig build ptx`, read by tools/kernels.py)") orelse false;

    var shared_imports: [shared_modules.len]nvptx.NamedModule = undefined;
    for (shared_modules, 0..) |s, i| shared_imports[i] = .{ .name = s.name, .mod = s.module(b, &cache) };
    const model_kernels = nvptx.compileModelKernelSets(b, gpu_target, target_model, has_ptxas, use_cubin, kernel_lines, &shared_imports);

    const aux_prim_mod = nvptx.createAuxPrimModule(b);
    const vision_image = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
        .tag = "vision",
        .src_path = "src/vision/kernels.zig",
        .label = "ViT Vision",
        .all_kernels_step = model_kernels.all_kernels_step,
    }).image;
    const pixtral_vision_image = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
        .tag = "pixtral_vision",
        .src_path = "src/vision/pixtral_kernels.zig",
        .label = "Pixtral Vision",
        .register_steps = true,
        .all_kernels_step = model_kernels.all_kernels_step,
    }).image;
    const glimmer_vision_image = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
        .tag = "glimmer_vision",
        .src_path = "src/vision/glimmer_vision_kernels.zig",
        .label = "Muse-Glimmer Vision",
        .register_steps = true,
        .all_kernels_step = model_kernels.all_kernels_step,
    }).image;
    const image_gen_image = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
        .tag = "image_gen",
        .src_path = "src/image_gen/kernels.zig",
        .label = "ImageGen DiT/VAE",
        .all_kernels_step = model_kernels.all_kernels_step,
    }).image;
    const jev_image = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
        .tag = "jev",
        .src_path = "src/audio/jev/kernels.zig",
        .label = "Jev-Tiny Audio Decision",
        .all_kernels_step = model_kernels.all_kernels_step,
    }).image;
    const nemochonk_image = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
        .tag = "nemochonk",
        .src_path = "src/nemochonk/kernels.zig",
        .label = "NemoChonk-Nano-95B",
        .register_steps = true,
        .all_kernels_step = model_kernels.all_kernels_step,
    }).image;
    const rag_image = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
        .tag = "rag",
        .src_path = "src/rag/kernels.zig",
        .label = "Qwen3 Local RAG",
        .register_steps = true,
        .all_kernels_step = model_kernels.all_kernels_step,
    }).image;
    const dflash_image = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
        .tag = "dflash",
        .src_path = "src/dflash/kernels.zig",
        .label = "DFlash-2 Speculative Drafter",
        .register_steps = true,
        .all_kernels_step = model_kernels.all_kernels_step,
    }).image;
    const glimmer_image = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
        .tag = "glimmer",
        .src_path = "src/glimmer/kernels.zig",
        .label = "Muse-Glimmer-1.5-30B",
        .register_steps = true,
        .all_kernels_step = model_kernels.all_kernels_step,
    }).image;

    // ---- Host modules -------------------------------------------------------
    const quant_mod = quant.module(b, &cache);
    const model_mod = model.module(b, &cache);
    const runtime_mod = runtime.module(b, &cache);
    const blocks_mod = blocks.module(b, &cache);
    const models_mod = models.module(b, &cache);

    const weights_mod = b.createModule(.{
        .root_source_file = b.path("src/weights/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "quant", .module = quant_mod }, .{ .name = "model", .module = model_mod } },
    });
    const cuda_mod = b.createModule(.{
        .root_source_file = b.path("src/cuda/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    cuda_mod.linkSystemLibrary("cuda", .{ .use_pkg_config = .no });

    const engine_mod = b.createModule(.{
        .root_source_file = b.path("src/engine/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "cuda", .module = cuda_mod }, .{ .name = "runtime", .module = runtime_mod } },
    });
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/bench/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "cuda", .module = cuda_mod }, .{ .name = "runtime", .module = runtime_mod } },
    });
    const validate_mod = b.createModule(.{ .root_source_file = b.path("src/validate/root.zig"), .target = target, .optimize = optimize });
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
        .imports = &.{ .{ .name = "cuda", .module = cuda_mod }, .{ .name = "weights", .module = weights_mod } },
    });
    vision_mod.addAnonymousImport("pixtral_vision_kernel_image", .{ .root_source_file = pixtral_vision_image });
    vision_mod.addAnonymousImport("glimmer_vision_kernel_image", .{ .root_source_file = glimmer_vision_image });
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
            .{ .name = "quant", .module = quant_mod },
            .{ .name = "tokenizer", .module = tokenizer_mod },
        },
    });
    const l3_cache_mod = b.createModule(.{
        .root_source_file = b.path("src/l3_cache/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const nemochonk_mod = b.createModule(.{
        .root_source_file = b.path("src/nemochonk/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "engine", .module = engine_mod },
            .{ .name = "weights", .module = weights_mod },
            .{ .name = "quant", .module = quant_mod },
            .{ .name = "tokenizer", .module = tokenizer_mod },
            .{ .name = "l3_cache", .module = l3_cache_mod },
        },
    });
    nemochonk_mod.addAnonymousImport("nemochonk_kernel_image", .{ .root_source_file = nemochonk_image });
    const rag_mod = b.createModule(.{
        .root_source_file = b.path("src/rag/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "weights", .module = weights_mod },
            .{ .name = "tokenizer", .module = tokenizer_mod },
        },
    });
    const guard_mod = b.createModule(.{
        .root_source_file = b.path("src/guard/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "weights", .module = weights_mod },
        },
    });
    const dflash_mod = b.createModule(.{
        .root_source_file = b.path("src/dflash/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "weights", .module = weights_mod },
            .{ .name = "quant", .module = quant_mod },
        },
    });
    dflash_mod.addAnonymousImport("dflash_kernel_image", .{ .root_source_file = dflash_image });
    const glimmer_mod = b.createModule(.{
        .root_source_file = b.path("src/glimmer/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "weights", .module = weights_mod },
            .{ .name = "quant", .module = quant_mod },
            .{ .name = "model", .module = model_mod },
            .{ .name = "tokenizer", .module = tokenizer_mod },
            .{ .name = "dflash", .module = dflash_mod },
            .{ .name = "l3_cache", .module = l3_cache_mod },
        },
    });
    glimmer_mod.addAnonymousImport("glimmer_kernel_image", .{ .root_source_file = glimmer_image });
    nemochonk_mod.addImport("dflash", dflash_mod);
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
            .{ .name = "nemochonk", .module = nemochonk_mod },
            .{ .name = "glimmer", .module = glimmer_mod },
            .{ .name = "dflash", .module = dflash_mod },
            .{ .name = "rag", .module = rag_mod },
            .{ .name = "guard", .module = guard_mod },
            .{ .name = "quant", .module = quant_mod },
            .{ .name = "blocks", .module = blocks_mod },
            .{ .name = "runtime", .module = runtime_mod },
            .{ .name = "models", .module = models_mod },
            .{ .name = "l3_cache", .module = l3_cache_mod },
        },
    });

    const lib_mod = b.addModule("neutrino", .{ .root_source_file = b.path("src/root.zig"), .target = target, .optimize = optimize });
    for (shared_imports) |s| lib_mod.addImport(s.name, s.mod);
    lib_mod.addImport("weights", weights_mod);
    lib_mod.addImport("tokenizer", tokenizer_mod);
    lib_mod.addImport("cuda", cuda_mod);
    lib_mod.addImport("engine", engine_mod);
    lib_mod.addImport("bench", bench_mod);
    lib_mod.addImport("validate", validate_mod);
    lib_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = model_kernels.ptx_toy });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "neutrino", .module = lib_mod }},
    });
    exe_mod.addOptions("build_options", build_options);
    const exe = b.addExecutable(.{ .name = "neutrino", .root_module = exe_mod });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run neutrino").dependOn(&run_cmd.step);

    const gen_profile = b.addExecutable(.{
        .name = "gen-profile",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/gen_profile.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "quant", .module = quant_mod },
                .{ .name = "model", .module = model_mod },
                .{ .name = "weights", .module = weights_mod },
            },
        }),
    });
    const profile_cmd = b.addRunArtifact(gen_profile);
    profile_cmd.addPassthruArgs();
    b.step("profile", "Generate a quantisation profile: -- <file.gguf> [out.zon]").dependOn(&profile_cmd.step);

    // ---- CPU Unit Tests -----------------------------------------------------
    const test_step = b.step("test", "Run CPU unit tests");
    for (shared_modules) |s| {
        const run = b.addRunArtifact(b.addTest(.{ .name = s.name, .root_module = s.testModule(b, &cache, target) }));
        b.step(b.fmt("test-{s}", .{s.name}), b.fmt("Run the {s} unit tests", .{s.name})).dependOn(&run.step);
        test_step.dependOn(&run.step);
    }
    const HostTest = struct { name: []const u8, module: *std.Build.Module };
    for ([_]HostTest{
        .{ .name = "weights", .module = weights_mod },
        .{ .name = "l3-cache", .module = l3_cache_mod },
        .{ .name = "tokenizer", .module = tokenizer_mod },
        .{ .name = "vision", .module = vision_mod },
        .{ .name = "image-gen", .module = image_gen_mod },
        .{ .name = "audio", .module = audio_mod },
        .{ .name = "nemochonk-unit", .module = nemochonk_mod },
        .{ .name = "glimmer-unit", .module = glimmer_mod },
        .{ .name = "dflash-unit", .module = dflash_mod },
        .{ .name = "rag-unit", .module = rag_mod },
        .{ .name = "guard-unit", .module = guard_mod },
        .{ .name = "serve", .module = serve_mod },
        .{ .name = "engine", .module = engine_mod },
        .{ .name = "cuda", .module = cuda_mod },
        .{ .name = "validate", .module = validate_mod },
        .{ .name = "cli", .module = exe.root_module },
    }) |h| {
        const run = b.addRunArtifact(b.addTest(.{ .name = h.name, .root_module = h.module }));
        b.step(b.fmt("test-{s}", .{h.name}), b.fmt("Run the {s} unit tests", .{h.name})).dependOn(&run.step);
        test_step.dependOn(&run.step);
    }
    for (model_kernels.selected_kernel_objects[0..model_kernels.selected_kernel_count]) |k| test_step.dependOn(&k.step);
    if (has_ptxas) test_step.dependOn(model_kernels.assemble_step);

    // ---- Harnesses, server, formatting & lint -------------------------------
    harnesses.configure(b, .{
        .target = target,
        .optimize = optimize,
        .serve_optimize = serve_optimize,
        .gpu_target = gpu_target,
        .aux_prim_mod = aux_prim_mod,
        .has_ptxas = has_ptxas,
        .use_cubin = use_cubin,
        .is_multi_client = is_multi_client,
        .target_model = target_model,
        .prof = prof,
        .model_kernels = model_kernels,
        .vision_image = vision_image,
        .image_gen_image = image_gen_image,
        .jev_image = jev_image,
        .nemochonk_image = nemochonk_image,
        .rag_image = rag_image,
        .test_step = test_step,
        .quant_mod = quant_mod,
        .model_mod = model_mod,
        .runtime_mod = runtime_mod,
        .blocks_mod = blocks_mod,
        .models_mod = models_mod,
        .cuda_mod = cuda_mod,
        .engine_mod = engine_mod,
        .weights_mod = weights_mod,
        .validate_mod = validate_mod,
        .tokenizer_mod = tokenizer_mod,
        .vision_mod = vision_mod,
        .image_gen_mod = image_gen_mod,
        .audio_mod = audio_mod,
        .nemochonk_mod = nemochonk_mod,
        .glimmer_mod = glimmer_mod,
        .dflash_mod = dflash_mod,
        .rag_mod = rag_mod,
        .guard_mod = guard_mod,
        .serve_mod = serve_mod,
    });
    harnesses.addFmtAndLint(b);

    // Standalone portable NemoChonk-95B MoE calibration binary (for Colab H100/L4 with `-Dcubin=false`).
    const nemochonk_cal_exe = b.addExecutable(.{
        .name = "nemochonk-cal",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/colab/nemochonk_cal.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "cuda", .module = cuda_mod },
                .{ .name = "tokenizer", .module = tokenizer_mod },
                .{ .name = "nemochonk", .module = nemochonk_mod },
            },
        }),
    });
    const install_nc_cal = b.addInstallArtifact(nemochonk_cal_exe, .{});
    b.step("build-nemochonk-cal", "Build standalone NemoChonk-95B MoE calibration CLI").dependOn(&install_nc_cal.step);
}
