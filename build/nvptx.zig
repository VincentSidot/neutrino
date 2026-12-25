//! Shared NVPTX (`Zig -> PTX -> ptxas -> cubin/sass`) build helpers (`#90`).
//!
//! Eliminates duplicated `addObject -> ptxas -> cuobjdump` boilerplate across
//! LLM model kernel sets and auxiliary multimodal engines (`vision`, `image_gen`,
//! `jev`, `stt`, `tts`), and wires shared `src/kernels/prim.zig` into all
//! auxiliary NVPTX modules.

const std = @import("std");

/// Compiled auxiliary NVPTX artifact returned by `compileAuxKernel`.
pub const AuxKernel = struct {
    /// Embedded `.cubin` (when `use_cubin`) or raw `.ptx`.
    image: std.Build.LazyPath,
    /// Optional `assemble-<tag>` step when `register_steps` is true.
    assemble_step: ?*std.Build.Step = null,
};

/// Options for compiling one standalone auxiliary NVPTX kernel file.
pub const AuxKernelSpec = struct {
    /// Short identifier (e.g. `"vision"`, `"image_gen"`, `"jev"`, `"stt"`, `"tts"`).
    tag: []const u8,
    /// Source path relative to repo root (e.g. `"src/vision/kernels.zig"`).
    src_path: []const u8,
    /// Human-readable label for `ptx-<tag>` / `assemble-<tag>` / `sass-<tag>` steps.
    label: []const u8,
    /// Register user-facing `ptx-<tag>`, `assemble-<tag>`, and `sass-<tag>` steps.
    register_steps: bool = false,
    /// Attach object + `ptxas` steps to `all_kernels_step` when non-null.
    all_kernels_step: ?*std.Build.Step = null,
};

/// Creates the shared target-less auxiliary device primitives module (`src/kernels/prim.zig`).
pub fn createAuxPrimModule(b: *std.Build) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/kernels/prim.zig"),
    });
}

/// Creates the shared target-less auxiliary device ops module (`src/blocks/ops/root.zig`).
pub fn createAuxOpsModule(b: *std.Build) *std.Build.Module {
    const mathx_mod = b.createModule(.{
        .root_source_file = b.path("src/mathx/root.zig"),
    });
    return b.createModule(.{
        .root_source_file = b.path("src/blocks/ops/root.zig"),
        .imports = &.{.{ .name = "mathx", .module = mathx_mod }},
    });
}

/// Compiles a standalone auxiliary NVPTX kernel (`Zig -> PTX -> ptxas sm_86 -O3`)
/// with the shared `prim` and `ops` device modules imported automatically.
pub fn compileAuxKernel(
    b: *std.Build,
    gpu_target: std.Build.ResolvedTarget,
    aux_prim_mod: *std.Build.Module,
    has_ptxas: bool,
    use_cubin: bool,
    spec: AuxKernelSpec,
) AuxKernel {
    const aux_ops_mod = createAuxOpsModule(b);
    const aux_quant_mod = b.createModule(.{
        .root_source_file = b.path("src/quant/root.zig"),
    });
    const kmod = b.createModule(.{
        .root_source_file = b.path(spec.src_path),
        .target = gpu_target,
        .optimize = .ReleaseFast,
        .imports = &.{
            .{ .name = "prim", .module = aux_prim_mod },
            .{ .name = "ops", .module = aux_ops_mod },
            .{ .name = "quant", .module = aux_quant_mod },
        },
    });
    const obj = b.addObject(.{ .name = b.fmt("kernels_{s}", .{spec.tag}), .root_module = kmod });
    const ptx = obj.getEmittedAsm();

    const ptxas = b.addSystemCommand(&.{ "ptxas", "--gpu-name", "sm_86", "-O3" });
    ptxas.addFileArg(ptx);
    ptxas.addArg("-o");
    const cubin = ptxas.addOutputFileArg(b.fmt("kernels_{s}.cubin", .{spec.tag}));

    if (spec.all_kernels_step) |all_step| {
        all_step.dependOn(&obj.step);
        if (has_ptxas) all_step.dependOn(&ptxas.step);
    }

    var assemble_step: ?*std.Build.Step = null;
    if (spec.register_steps) {
        const ptx_step = b.step(b.fmt("ptx-{s}", .{spec.tag}), b.fmt("Install {s} PTX in zig-out/", .{spec.label}));
        ptx_step.dependOn(&b.addInstallFile(ptx, b.fmt("kernels_{s}.ptx", .{spec.tag})).step);

        const asm_step = b.step(b.fmt("assemble-{s}", .{spec.tag}), b.fmt("Assemble {s} NVPTX kernels with ptxas", .{spec.label}));
        asm_step.dependOn(&obj.step);
        if (has_ptxas) asm_step.dependOn(&ptxas.step);
        assemble_step = asm_step;

        const cuobjdump = b.addSystemCommand(&.{ "cuobjdump", "-sass" });
        cuobjdump.addFileArg(cubin);
        const sass = cuobjdump.captureStdOut(.{});
        const sass_step = b.step(b.fmt("sass-{s}", .{spec.tag}), b.fmt("Assemble {s} PTX and install SASS listing", .{spec.label}));
        sass_step.dependOn(&b.addInstallFile(cubin, b.fmt("kernels_{s}.cubin", .{spec.tag})).step);
        sass_step.dependOn(&b.addInstallFile(sass, b.fmt("kernels_{s}.sass", .{spec.tag})).step);
    }

    return .{
        .image = if (use_cubin) cubin else ptx,
        .assemble_step = assemble_step,
    };
}

/// A module whose `images` are the embedded kernel modules of a model, in
/// part order: what `engine.Engine.init` loads.
pub fn imagesModule(b: *std.Build, name: []const u8, images: []const std.Build.LazyPath) *std.Build.Module {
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

/// Compiled LLM kernel sets returned by `compileModelKernelSets`.
pub const ModelKernels = struct {
    ptx_toy: std.Build.LazyPath,
    ptx_expert_probe: std.Build.LazyPath,
    images_first_layer: []const std.Build.LazyPath,
    images_model: []const std.Build.LazyPath,
    images_qwen4_first_layer: []const std.Build.LazyPath,
    images_qwen4_model: []const std.Build.LazyPath,
    images_qwen4_mtp: []const std.Build.LazyPath,
    images_qwen4_prefill: []const std.Build.LazyPath,
    images_qwen4_mtp_prefill: []const std.Build.LazyPath,
    assemble_step: *std.Build.Step,
    all_kernels_step: *std.Build.Step,
    selected_kernel_objects: [16]*std.Build.Step.Compile,
    selected_kernel_count: usize,
};

/// Named shared module pair passed into LLM kernel compilation.
pub const NamedModule = struct {
    name: []const u8,
    mod: *std.Build.Module,
};

/// Compiles all 9 LLM model kernel sets (`toy`, `expert_probe`, Inkling, Qwen4)
/// and registers `ptx`, `sass`, `assemble`, and `test-all-kernels` steps.
pub fn compileModelKernelSets(
    b: *std.Build,
    gpu_target: std.Build.ResolvedTarget,
    target_model: []const u8,
    has_ptxas: bool,
    use_cubin: bool,
    kernel_lines: bool,
    shared_imports: []const NamedModule,
) ModelKernels {
    const ptx_step = b.step("ptx", "Install the selected target model's PTX in zig-out/ for reading");
    const sass_step = b.step("sass", "Assemble the selected target model's PTX with ptxas and install SASS listings");
    const assemble_step = b.step("assemble", "Assemble the selected target model's PTX with ptxas (checks inline PTX)");
    const all_kernels_step = b.step("test-all-kernels", "Compile and assemble every registered model's kernels (including Inkling)");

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
                .optimize = .ReleaseFast,
                .strip = if (kernel_lines) false else null,
            });
            for (shared_imports) |s| kernels_mod.addImport(s.name, s.mod);
            kernels_mod.addOptions("kernel_options", set_options);
            const kernels = b.addObject(.{ .name = name, .root_module = kernels_mod });
            const set_ptx = kernels.getEmittedAsm();
            if (part == 0) ptx_of[idx] = set_ptx;
            all_kernels_step.dependOn(&kernels.step);
            if (is_selected) {
                selected_kernel_objects[selected_kernel_count] = kernels;
                selected_kernel_count += 1;
            }
            const install_ptx = b.addInstallFile(set_ptx, b.fmt("{s}.ptx", .{name}));
            set_ptx_step.dependOn(&install_ptx.step);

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
    if (!selected_found) std.debug.panic(
        "unknown -Dtarget-model='{s}' (expected one of: toy, expert_probe, inkling_first_layer, inkling2_mini, qwen4_first_layer, qwen4_35b_a3b, qwen4_mtp)",
        .{target_model},
    );

    return .{
        .ptx_toy = ptx_of[0],
        .ptx_expert_probe = ptx_of[1],
        .images_first_layer = images_of[2],
        .images_model = images_of[3],
        .images_qwen4_first_layer = images_of[4],
        .images_qwen4_model = images_of[5],
        .images_qwen4_mtp = images_of[6],
        .images_qwen4_prefill = images_of[7],
        .images_qwen4_mtp_prefill = images_of[8],
        .assemble_step = assemble_step,
        .all_kernels_step = all_kernels_step,
        .selected_kernel_objects = selected_kernel_objects,
        .selected_kernel_count = selected_kernel_count,
    };
}
