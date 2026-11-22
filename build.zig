const std = @import("std");
const zlinter = @import("zlinter");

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
        return mod;
    }

    /// Host instance used as the root of a test executable.
    fn testModule(self: *const Shared, b: *std.Build, cache: *Cache, target: std.Build.ResolvedTarget) *std.Build.Module {
        const mod = b.createModule(.{ .root_source_file = b.path(self.path), .target = target });
        for (self.deps) |dep| mod.addImport(dep.name, dep.module(b, cache));
        return mod;
    }
};
const Cache = std.StringHashMap(*std.Build.Module);

const quant: Shared = .{ .name = "quant", .path = "src/quant/root.zig" };
const model: Shared = .{ .name = "model", .path = "src/model/root.zig", .deps = &.{&quant} };
const mathx: Shared = .{ .name = "mathx", .path = "src/mathx/root.zig" };
const runtime: Shared = .{ .name = "runtime", .path = "src/runtime/root.zig", .deps = &.{ &quant, &model } };
const blocks: Shared = .{ .name = "blocks", .path = "src/blocks/root.zig", .deps = &.{ &quant, &model, &mathx } };
const models: Shared = .{ .name = "models", .path = "src/models/root.zig", .deps = &.{ &quant, &model, &blocks, &runtime } };
const shared_modules = [_]*const Shared{ &quant, &mathx, &model, &runtime, &blocks, &models };

/// Build graph. Steps: run, test, test-gpu, profile, ptx, sass, fmt, lint.
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    var cache: Cache = .init(b.allocator);

    // ---- Device code: Zig -> PTX --------------------------------------------
    const gpu_target = b.resolveTargetQuery(.{
        .cpu_arch = .nvptx64,
        .os_tag = .cuda,
        .cpu_model = .{ .explicit = &std.Target.nvptx.cpu.sm_86 },
    });
    const kernels_mod = b.createModule(.{
        .root_source_file = b.path("src/kernels/root.zig"),
        .target = gpu_target,
        // Kernels are always optimised: Debug kernels are not a supported mode.
        .optimize = .ReleaseFast,
    });
    for (shared_modules) |s| kernels_mod.addImport(s.name, s.module(b, &cache));
    const kernels = b.addObject(.{ .name = "kernels", .root_module = kernels_mod });
    // The NVPTX backend only emits assembly; the "object" is never produced.
    const ptx = kernels.getEmittedAsm();

    const ptx_step = b.step("ptx", "Install the kernels' PTX in zig-out/ for reading");
    ptx_step.dependOn(&b.addInstallFile(ptx, "kernels.ptx").step);

    // Offline assembly with the toolkit's ptxas, for reading the SASS. The
    // driver JIT-compiles the embedded PTX at run time, so this is not what
    // runs unless the cubin itself gets embedded (architecture.md, choice 8).
    const ptxas = b.addSystemCommand(&.{ "ptxas", "--gpu-name", "sm_86", "-O3" });
    ptxas.addFileArg(ptx);
    ptxas.addArg("-o");
    const cubin = ptxas.addOutputFileArg("kernels.cubin");
    const cuobjdump = b.addSystemCommand(&.{ "cuobjdump", "-sass" });
    cuobjdump.addFileArg(cubin);
    const sass = cuobjdump.captureStdOut(.{});
    const sass_step = b.step("sass", "Assemble the PTX with ptxas and install the SASS listing");
    sass_step.dependOn(&b.addInstallFile(cubin, "kernels.cubin").step);
    sass_step.dependOn(&b.addInstallFile(sass, "kernels.sass").step);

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
    for (shared_modules) |s| lib_mod.addImport(s.name, s.module(b, &cache));
    lib_mod.addImport("weights", weights_mod);
    lib_mod.addImport("cuda", cuda_mod);
    lib_mod.addImport("engine", engine_mod);
    lib_mod.addImport("bench", bench_mod);
    lib_mod.addImport("validate", validate_mod);
    lib_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx });

    const exe = b.addExecutable(.{
        .name = "neutrino",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "neutrino", .module = lib_mod }},
        }),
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
        .{ .name = "cuda", .module = cuda_mod },
        .{ .name = "validate", .module = validate_mod },
        .{ .name = "cli", .module = exe.root_module },
    }) |h| {
        const run = b.addRunArtifact(b.addTest(.{ .name = h.name, .root_module = h.module }));
        b.step(b.fmt("test-{s}", .{h.name}), b.fmt("Run the {s} unit tests", .{h.name})).dependOn(&run.step);
        test_step.dependOn(&run.step);
    }
    // Compiling the kernels is part of the CPU tests: a kernel that no longer
    // builds must block a commit. So is assembling them where the toolkit is
    // installed: inline PTX is only checked by ptxas.
    test_step.dependOn(&kernels.step);
    if (b.findProgram(.{ .names = &.{"ptxas"} }) != null) test_step.dependOn(&ptxas.step);

    // `test-gpu` runs on the card. Machine safety (AGENTS.md) applies.
    const gpu_tests_mod = b.createModule(.{
        .root_source_file = b.path("src/cuda/smoke.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "cuda", .module = cuda_mod }},
    });
    gpu_tests_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx });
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
    levels_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx });
    const levels_test = b.addTest(.{ .name = "gpu-levels", .root_module = levels_mod });
    test_gpu_step.dependOn(&b.addRunArtifact(levels_test).step);
    // The GPU tests must keep compiling even where they cannot run.
    test_step.dependOn(&levels_test.step);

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
    ref_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx });
    const ref_test = b.addTest(.{ .name = "ref-experts", .root_module = ref_mod });
    const test_ref_step = b.step("test-ref", "Run tests against the real weights and the reference dumps (GPU)");
    test_ref_step.dependOn(&b.addRunArtifact(ref_test).step);
    test_step.dependOn(&ref_test.step);

    const ref_layer_mod = b.createModule(.{
        .root_source_file = b.path("tests/ref_layer.zig"),
        .target = target,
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
    ref_layer_mod.addOptions("ref_options", ref_options);
    ref_layer_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ptx });
    const ref_layer_test = b.addTest(.{ .name = "ref-layer", .root_module = ref_layer_mod });
    const test_layer_step = b.step("test-layer", "Run the first-layer test against the reference dumps (GPU)");
    test_layer_step.dependOn(&b.addRunArtifact(ref_layer_test).step);
    test_ref_step.dependOn(&b.addRunArtifact(ref_layer_test).step);
    test_step.dependOn(&ref_layer_test.step);

    // ---- Formatting and lint ---------------------------------------------------
    // `zig build fmt` rewrites the sources in place; `zig build lint` only
    // reports (formatting is checked there by the `require_fmt` rule).
    const fmt_step = b.step("fmt", "Format sources in place");
    fmt_step.dependOn(&b.addFmt(.{
        .paths = &.{ b.path("build.zig"), b.path("build.zig.zon"), b.path("src"), b.path("tools"), b.path("tests") },
    }).step);

    const lint_step = b.step("lint", "Lint sources (zlinter)");
    lint_step.dependOn(lint: {
        var lint = zlinter.builder(b, .{});
        lint.addRule(.{ .builtin = .require_fmt }, .{});
        lint.addRule(.{ .builtin = .build_zig_zon }, .{});
        lint.addRule(.{ .builtin = .field_naming }, .{});
        lint.addRule(.{ .builtin = .declaration_naming }, .{});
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
