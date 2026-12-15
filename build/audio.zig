//! Modular build wiring for optional NVPTX audio kernels (`#72`, `#73`, `#74`).
//!
//! Kept outside `build.zig` so adding STT (`Cohere Transcribe 2.0 Nano`) and
//! TTS (`VoXtream3`) stays self-contained and adds ZERO compilation/CUBIN
//! overhead to text-only profiles (`full-1m`, `solo-32k`).

const std = @import("std");
const nvptx = @import("nvptx.zig");

/// Optional compiled audio kernel artifacts returned to `build.zig`.
pub const AudioArtifacts = struct {
    /// Compiled `kernels_stt.cubin` (or `.ptx`) when `-Denable-stt=true`, else `null`.
    stt_image: ?std.Build.LazyPath = null,
    /// Step that assembles `kernels_stt.ptx` via `ptxas --gpu-name sm_86 -O3`.
    assemble_stt_step: ?*std.Build.Step = null,
    /// Compiled `kernels_tts.cubin` (or `.ptx`) when `-Denable-tts=true`, else `null`.
    tts_image: ?std.Build.LazyPath = null,
    /// Step that assembles `kernels_tts.ptx` via `ptxas --gpu-name sm_86 -O3`.
    assemble_tts_step: ?*std.Build.Step = null,
};

/// Registers optional NVPTX audio kernel compilation, `assemble-{stt,tts}` /
/// `sass-{stt,tts}` steps, and the GPU harnesses `test-qwen4-{stt,tts}` when enabled.
pub fn configure(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    gpu_target: std.Build.ResolvedTarget,
    aux_prim_mod: *std.Build.Module,
    has_ptxas: bool,
    use_cubin: bool,
    enable_stt: bool,
    enable_tts: bool,
    cuda_mod: *std.Build.Module,
    audio_mod: *std.Build.Module,
) AudioArtifacts {
    var out: AudioArtifacts = .{};

    if (enable_stt) {
        const built = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
            .tag = "stt",
            .src_path = "src/audio/stt/kernels.zig",
            .label = "Cohere Transcribe 2.0 Nano STT",
            .register_steps = true,
        });
        out.stt_image = built.image;
        out.assemble_stt_step = built.assemble_step;

        const stt_test_mod = b.createModule(.{
            .root_source_file = b.path("tests/qwen4_stt.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "cuda", .module = cuda_mod },
                .{ .name = "audio", .module = audio_mod },
            },
        });
        stt_test_mod.addAnonymousImport("stt_kernel_image", .{ .root_source_file = built.image });
        const stt_test = b.addTest(.{ .name = "qwen4-stt", .root_module = stt_test_mod });
        const stt_run = b.addRunArtifact(stt_test);
        stt_run.has_side_effects = true;
        b.step("test-qwen4-stt", "Verify Cohere Transcribe 2.0 Nano GPU STT parity & eviction (#73)").dependOn(&stt_run.step);
        b.step("build-qwen4-stt", "Compile GPU STT harness without running it on the card").dependOn(&stt_test.step);
    }

    if (enable_tts) {
        const built = nvptx.compileAuxKernel(b, gpu_target, aux_prim_mod, has_ptxas, use_cubin, .{
            .tag = "tts",
            .src_path = "src/audio/tts/kernels.zig",
            .label = "VoXtream3 + Mimi TTS",
            .register_steps = true,
        });
        out.tts_image = built.image;
        out.assemble_tts_step = built.assemble_step;

        const tts_test_mod = b.createModule(.{
            .root_source_file = b.path("tests/qwen4_tts.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "cuda", .module = cuda_mod },
                .{ .name = "audio", .module = audio_mod },
            },
        });
        tts_test_mod.addAnonymousImport("tts_kernel_image", .{ .root_source_file = built.image });
        const tts_test = b.addTest(.{ .name = "qwen4-tts", .root_module = tts_test_mod });
        const tts_run = b.addRunArtifact(tts_test);
        tts_run.has_side_effects = true;
        b.step("test-qwen4-tts", "Verify VoXtream3 + Mimi GPU TTS parity, TTFA, RTF & eviction (#74)").dependOn(&tts_run.step);
        b.step("build-qwen4-tts", "Compile GPU TTS harness without running it on the card").dependOn(&tts_test.step);
    }

    return out;
}
