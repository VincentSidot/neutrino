//! Modular build wiring for optional NVPTX audio kernels (`#72`, `#73`, `#74`).
//!
//! Kept outside `build.zig` so adding STT (`Cohere Transcribe 2.0 Nano`) and
//! TTS (`VoXtream3`) stays self-contained and adds ZERO compilation/CUBIN
//! overhead to text-only profiles (`full-1m`, `solo-32k`).

const std = @import("std");

/// Optional compiled audio kernel artifacts returned to `build.zig`.
pub const AudioArtifacts = struct {
    /// Compiled `kernels_stt.cubin` (or `.ptx`) when `-Denable-stt=true`, else `null`.
    stt_image: ?std.Build.LazyPath = null,
    /// Step that assembles `kernels_stt.ptx` via `ptxas --gpu-name sm_86 -O3`.
    assemble_stt_step: ?*std.Build.Step = null,
};

/// Registers optional NVPTX audio kernel compilation and `assemble-stt` / `sass-stt`
/// steps. When `enable_stt == false`, no NVPTX STT object or `ptxas` step is added
/// to default builds.
pub fn configure(
    b: *std.Build,
    gpu_target: std.Build.ResolvedTarget,
    has_ptxas: bool,
    use_cubin: bool,
    enable_stt: bool,
) AudioArtifacts {
    if (!enable_stt) return .{};

    const stt_kernels_mod = b.createModule(.{
        .root_source_file = b.path("src/audio/stt/kernels.zig"),
        .target = gpu_target,
        .optimize = .ReleaseFast,
    });
    const stt_obj = b.addObject(.{ .name = "kernels_stt", .root_module = stt_kernels_mod });
    const stt_ptx = stt_obj.getEmittedAsm();

    const ptx_step = b.step("ptx-stt", "Install Cohere Transcribe 2.0 Nano STT PTX in zig-out/");
    ptx_step.dependOn(&b.addInstallFile(stt_ptx, "kernels_stt.ptx").step);

    const stt_ptxas = b.addSystemCommand(&.{ "ptxas", "--gpu-name", "sm_86", "-O3" });
    stt_ptxas.addFileArg(stt_ptx);
    stt_ptxas.addArg("-o");
    const stt_cubin = stt_ptxas.addOutputFileArg("kernels_stt.cubin");

    const assemble_step = b.step("assemble-stt", "Assemble STT NVPTX kernels with ptxas (checks spills & registers)");
    assemble_step.dependOn(&stt_obj.step);
    if (has_ptxas) assemble_step.dependOn(&stt_ptxas.step);

    const cuobjdump = b.addSystemCommand(&.{ "cuobjdump", "-sass" });
    cuobjdump.addFileArg(stt_cubin);
    const stt_sass = cuobjdump.captureStdOut(.{});
    const sass_step = b.step("sass-stt", "Assemble STT PTX and install SASS listing in zig-out/");
    sass_step.dependOn(&b.addInstallFile(stt_cubin, "kernels_stt.cubin").step);
    sass_step.dependOn(&b.addInstallFile(stt_sass, "kernels_stt.sass").step);

    return .{
        .stt_image = if (use_cubin) stt_cubin else stt_ptx,
        .assemble_stt_step = assemble_step,
    };
}
