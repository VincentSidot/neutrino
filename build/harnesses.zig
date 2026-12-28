//! GPU test/benchmark harnesses, `neutrino-serve` executable, and `fmt`/`lint`
//! step wiring extracted from `build.zig` (`#90`).

const std = @import("std");
const zlinter = @import("zlinter");
const nvptx = @import("nvptx.zig");
const audio_build = @import("audio.zig");
const profiles = @import("profiles.zig");
const qa_build = @import("qa.zig");

/// Bundle of modules and kernel images passed from `build.zig` into harness setup.
pub const Context = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    serve_optimize: std.lang.Optimize,
    gpu_target: std.Build.ResolvedTarget,
    aux_prim_mod: *std.Build.Module,
    has_ptxas: bool,
    use_cubin: bool,
    is_multi_client: bool,
    target_model: []const u8,
    prof: profiles.BuildProfile,
    model_kernels: nvptx.ModelKernels,
    vision_image: std.Build.LazyPath,
    image_gen_image: std.Build.LazyPath,
    jev_image: std.Build.LazyPath,
    nemochonk_image: std.Build.LazyPath,
    rag_image: std.Build.LazyPath,
    test_step: *std.Build.Step,
    quant_mod: *std.Build.Module,
    model_mod: *std.Build.Module,
    runtime_mod: *std.Build.Module,
    blocks_mod: *std.Build.Module,
    models_mod: *std.Build.Module,
    cuda_mod: *std.Build.Module,
    engine_mod: *std.Build.Module,
    weights_mod: *std.Build.Module,
    validate_mod: *std.Build.Module,
    tokenizer_mod: *std.Build.Module,
    vision_mod: *std.Build.Module,
    image_gen_mod: *std.Build.Module,
    audio_mod: *std.Build.Module,
    nemochonk_mod: *std.Build.Module,
    glimmer_mod: *std.Build.Module,
    dflash_mod: *std.Build.Module,
    rag_mod: *std.Build.Module,
    guard_mod: *std.Build.Module,
    serve_mod: *std.Build.Module,
};

/// Registers all GPU/reference test harnesses, `neutrino-serve`, and `trace-qsa`.
pub fn configure(b: *std.Build, ctx: Context) void {
    // 1. Standalone ImageGen GPU parity harnesses (`#83`).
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
            .target = ctx.target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "image_gen", .module = ctx.image_gen_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "vision", .module = ctx.vision_mod },
            },
        });
        mod.addAnonymousImport("image_gen_kernel_image", .{ .root_source_file = ctx.image_gen_image });
        const run = b.addRunArtifact(b.addTest(.{ .name = ih.name, .root_module = mod }));
        run.has_side_effects = true;
        b.step(ih.step, ih.about).dependOn(&run.step);
    }

    // 2. Standalone Jev-Tiny audio-decision GPU harness (`#87`).
    {
        const jev_test_mod = b.createModule(.{
            .root_source_file = b.path("tests/jev_test.zig"),
            .target = ctx.target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "audio", .module = ctx.audio_mod },
                .{ .name = "serve", .module = ctx.serve_mod },
            },
        });
        jev_test_mod.addAnonymousImport("jev_kernel_image", .{ .root_source_file = ctx.jev_image });
        const jev_run = b.addRunArtifact(b.addTest(.{ .name = "jev-test", .root_module = jev_test_mod }));
        jev_run.has_side_effects = true;
        b.step("test-jev", "Validate Qwen-Audio-3.1-Jev-Tiny mel, audio encoder, and Mood/EOU/Barge-in on GPU (#87)").dependOn(&jev_run.step);
    }

    // 2a. Standalone Qwen3 Local RAG GPU parity & benchmark harness (`#145`).
    {
        const rag_test_mod = b.createModule(.{
            .root_source_file = b.path("tests/rag_test.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "rag", .module = ctx.rag_mod },
            },
        });
        rag_test_mod.addAnonymousImport("rag_kernel_image", .{ .root_source_file = ctx.rag_image });
        const rag_run = b.addRunArtifact(b.addTest(.{ .name = "rag-gpu", .root_module = rag_test_mod }));
        rag_run.has_side_effects = true;
        b.step("test-rag", "Validate Qwen3-Embedding-0.6B & Qwen3-Reranker-0.6B parity, speed, and 0 MiB eviction on GPU (#145)").dependOn(&rag_run.step);

        const guard_test_mod = b.createModule(.{
            .root_source_file = b.path("tests/guard_test.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "guard", .module = ctx.guard_mod },
            },
        });
        const guard_run = b.addRunArtifact(b.addTest(.{ .name = "guard-cpu", .root_module = guard_test_mod }));
        guard_run.has_side_effects = true;
        b.step("test-guard", "Validate DeBERTa-v3 prompt-injection guard CPU parity and latency (#142)").dependOn(&guard_run.step);
    }

    // 2b. Standalone NemoChonk-Nano-95B-A7B GPU parity & benchmark harness (`#116`).
    {
        const nc_test_mod = b.createModule(.{
            .root_source_file = b.path("tests/nemochonk.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "nemochonk", .module = ctx.nemochonk_mod },
            },
        });
        const nc_run = b.addRunArtifact(b.addTest(.{ .name = "nemochonk-gpu", .root_module = nc_test_mod }));
        nc_run.has_side_effects = true;
        b.step("test-nemochonk", "Validate NemoChonk-Nano-95B-A7B reference parity and decode speed on RTX 3090 (#116)").dependOn(&nc_run.step);

        const nc_dsa_mod = b.createModule(.{
            .root_source_file = b.path("tests/nemochonk_dsa.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "nemochonk", .module = ctx.nemochonk_mod },
            },
        });
        const nc_dsa_run = b.addRunArtifact(b.addTest(.{ .name = "nemochonk-dsa-gpu", .root_module = nc_dsa_mod }));
        nc_dsa_run.has_side_effects = true;
        b.step("test-nemochonk-dsa", "Validate NemoChonk DSA Lightning Indexer (ctx > 2048..1M) and compact Q8_0 KV cache (#121)").dependOn(&nc_dsa_run.step);

        const nc_prefill_mod = b.createModule(.{
            .root_source_file = b.path("tests/nemochonk_prefill.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "nemochonk", .module = ctx.nemochonk_mod },
            },
        });
        const nc_prefill_test = b.addTest(.{ .name = "nemochonk-prefill-gpu", .root_module = nc_prefill_mod });
        const nc_prefill_run = b.addRunArtifact(nc_prefill_test);
        nc_prefill_run.has_side_effects = true;
        b.step("test-nemochonk-prefill", "Validate NemoChonk batched prefill parity, MTP continuation, and speed on RTX 3090 (#121)").dependOn(&nc_prefill_run.step);

        const nc_g8i8_prefill_mod = b.createModule(.{
            .root_source_file = b.path("tests/nemochonk_g8i8_prefill.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "nemochonk", .module = ctx.nemochonk_mod },
            },
        });
        const nc_g8i8_prefill_test = b.addTest(.{ .name = "nemochonk-g8i8-prefill-gpu", .root_module = nc_g8i8_prefill_mod });
        const nc_g8i8_prefill_run = b.addRunArtifact(nc_g8i8_prefill_test);
        nc_g8i8_prefill_run.has_side_effects = true;
        b.step("test-nemochonk-g8i8-prefill", "Validate NemoChonk g8i8 + LoRA >=3k-token super-chunk prefill wave slicing (#168)").dependOn(&nc_g8i8_prefill_run.step);
        b.step("build-test-nemochonk-g8i8-prefill", "Compile NemoChonk g8i8 >=3k-token prefill GPU regression harness (#168)").dependOn(&b.addInstallArtifact(nc_g8i8_prefill_test, .{}).step);

        const nc_vision_mod = b.createModule(.{
            .root_source_file = b.path("tests/nemochonk_vision.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "vision", .module = ctx.vision_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "nemochonk", .module = ctx.nemochonk_mod },
            },
        });
        const nc_vision_run = b.addRunArtifact(b.addTest(.{ .name = "nemochonk-vision-gpu", .root_module = nc_vision_mod }));
        nc_vision_run.has_side_effects = true;
        b.step("test-nemochonk-vision", "Validate NemoChonk Pixtral Vision parity, 0 MiB at rest, and E2E multimodal decode on RTX 3090 (#128)").dependOn(&nc_vision_run.step);

        const nc_later_mod = b.createModule(.{
            .root_source_file = b.path("tests/nemochonk_later.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "nemochonk", .module = ctx.nemochonk_mod },
            },
        });
        const nc_later_run = b.addRunArtifact(b.addTest(.{ .name = "nemochonk-later-gpu", .root_module = nc_later_mod }));
        nc_later_run.has_side_effects = true;
        b.step("test-nemochonk-later", "A/B evaluate LaTER continuous latent reasoning on NemoChonk-Nano-95B-A7B (#133)").dependOn(&nc_later_run.step);

        const nc_dflash_mod = b.createModule(.{
            .root_source_file = b.path("src/nemochonk/test_dflash.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "nemochonk", .module = ctx.nemochonk_mod },
            },
        });
        const nc_dflash_test = b.addTest(.{ .name = "nemochonk-dflash-gpu", .root_module = nc_dflash_mod });
        const nc_dflash_run = b.addRunArtifact(nc_dflash_test);
        nc_dflash_run.has_side_effects = true;

        const nc_engram_mod = b.createModule(.{
            .root_source_file = b.path("src/nemochonk/test_engram_graft.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "nemochonk", .module = ctx.nemochonk_mod },
                .{ .name = "weights", .module = ctx.weights_mod },
                .{ .name = "quant", .module = ctx.quant_mod },
            },
        });
        const nc_engram_run = b.addRunArtifact(b.addTest(.{ .name = "nemochonk-engram-graft", .root_module = nc_engram_mod }));
        nc_engram_run.has_side_effects = true;
        b.step("test-nemochonk-engram", "Experimental NemoChonk-95B + LongCat-Engram (31.4B) statistical GPU benchmark").dependOn(&nc_engram_run.step);
        b.step("build-test-nemochonk-dflash", "Compile NemoChonk DFlash-2 GPU parity & benchmark harness without running GPU (#150/#151)").dependOn(&nc_dflash_test.step);
        b.step("test-nemochonk-dflash", "Validate NemoChonk-Nano-95B-A7B + DFlash-2 lossless parity and decode speed on RTX 3090 (#150/#151)").dependOn(&nc_dflash_run.step);

        const nc_ms_mod = b.createModule(.{
            .root_source_file = b.path("src/nemochonk/test_multislot.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
                .{ .name = "nemochonk", .module = ctx.nemochonk_mod },
            },
        });
        const nc_ms_test = b.addTest(.{ .name = "nemochonk-multislot", .root_module = nc_ms_mod });
        const nc_ms_run = b.addRunArtifact(nc_ms_test);
        nc_ms_run.has_side_effects = true;
        b.step("test-nemochonk-multislot", "A/B evaluate NemoChonk-95B multi-slot B=2..4 vs sequential Adaptive MTP on RTX 3090 (#133)").dependOn(&nc_ms_run.step);

        const glimmer_test_mod = b.createModule(.{
            .root_source_file = b.path("src/glimmer/test_main.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "glimmer", .module = ctx.glimmer_mod },
                .{ .name = "dflash", .module = ctx.dflash_mod },
                .{ .name = "vision", .module = ctx.vision_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
            },
        });
        const glimmer_test_bin = b.addTest(.{ .name = "glimmer-gpu", .root_module = glimmer_test_mod });
        const glimmer_run = b.addRunArtifact(glimmer_test_bin);
        glimmer_run.has_side_effects = true;
        b.step("test-glimmer", "Validate Muse-Glimmer-1.5-30B W=1 vs W=8/W=16 parity and DFlash-2 throughput on RTX 3090 (#152)").dependOn(&glimmer_run.step);
        b.step("build-test-glimmer", "Compile the Muse-Glimmer-1.5-30B GPU parity/speed harness without executing GPU (#152)").dependOn(&glimmer_test_bin.step);

        const glimmer_p3_mod = b.createModule(.{
            .root_source_file = b.path("src/glimmer/test_pass3.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "glimmer", .module = ctx.glimmer_mod },
                .{ .name = "dflash", .module = ctx.dflash_mod },
            },
        });
        const glimmer_p3_bin = b.addTest(.{ .name = "glimmer-pass3", .root_module = glimmer_p3_mod });
        const glimmer_p3_run = b.addRunArtifact(glimmer_p3_bin);
        glimmer_p3_run.has_side_effects = true;
        b.step("test-glimmer-pass3", "Diagnose Muse-Glimmer Pass 3 DFlash-2 acceptance & kernel latency (#157)").dependOn(&glimmer_p3_run.step);

        const glimmer_engram_mod = b.createModule(.{
            .root_source_file = b.path("src/glimmer/test_engram_graft.zig"),
            .target = ctx.target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "glimmer", .module = ctx.glimmer_mod },
                .{ .name = "weights", .module = ctx.weights_mod },
                .{ .name = "quant", .module = ctx.quant_mod },
                .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
            },
        });
        const glimmer_engram_bin = b.addTest(.{ .name = "glimmer-engram-graft", .root_module = glimmer_engram_mod });
        const glimmer_engram_run = b.addRunArtifact(glimmer_engram_bin);
        glimmer_engram_run.has_side_effects = true;
        b.step("test-glimmer-engram", "Experimental Muse-Glimmer + Qwen4-PLE cross-tokenizer Engram graft POC").dependOn(&glimmer_engram_run.step);
    }

    // 3. Low-level CUDA smoke, levels, and grid-barrier tests (`test-gpu`, `test-barrier`).
    const gpu_tests_mod = b.createModule(.{
        .root_source_file = b.path("src/cuda/smoke.zig"),
        .target = ctx.target,
        .optimize = ctx.optimize,
        .imports = &.{.{ .name = "cuda", .module = ctx.cuda_mod }},
    });
    gpu_tests_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ctx.model_kernels.ptx_toy });
    const test_gpu_step = b.step("test-gpu", "Run tests that need the GPU");
    test_gpu_step.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "gpu", .root_module = gpu_tests_mod })).step);

    const levels_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_levels.zig"),
        .target = ctx.target,
        .optimize = ctx.optimize,
        .imports = &.{
            .{ .name = "cuda", .module = ctx.cuda_mod },
            .{ .name = "engine", .module = ctx.engine_mod },
            .{ .name = "runtime", .module = ctx.runtime_mod },
            .{ .name = "models", .module = ctx.models_mod },
        },
    });
    levels_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ctx.model_kernels.ptx_toy });
    const levels_test = b.addTest(.{ .name = "gpu-levels", .root_module = levels_mod });
    test_gpu_step.dependOn(&b.addRunArtifact(levels_test).step);
    ctx.test_step.dependOn(&levels_test.step);

    const barrier_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_barrier.zig"),
        .target = ctx.target,
        .optimize = ctx.optimize,
        .imports = &.{
            .{ .name = "cuda", .module = ctx.cuda_mod },
            .{ .name = "runtime", .module = ctx.runtime_mod },
        },
    });
    barrier_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ctx.model_kernels.ptx_toy });
    const barrier_test = b.addTest(.{ .name = "gpu-barrier", .root_module = barrier_mod });
    const barrier_run = b.addRunArtifact(barrier_test);
    barrier_run.has_side_effects = true;
    b.step("test-barrier", "Stress test of the grid barrier on the card").dependOn(&barrier_run.step);
    test_gpu_step.dependOn(&barrier_run.step);
    ctx.test_step.dependOn(&barrier_test.step);
    qa_build.configure(b, levels_test, barrier_test);

    // 4. Reference dumps (`test-ref`, `test-layer`, `test-inkling`, `test-qwen4-layer`, `test-qwen4`).
    const home = b.graph.environ_map.get("HOME") orelse "";
    const ref_options = b.addOptions();
    ref_options.addOption([]const u8, "model_path", b.option([]const u8, "model", "Weights file for test-ref") orelse
        b.fmt("{s}/.local/share/llamacpp-models/inkling-2-mini-UD-IQ4_XS.gguf", .{home}));
    ref_options.addOption([]const u8, "ref_dir", b.option([]const u8, "ref", "Reference dumps for test-ref") orelse
        b.fmt("{s}/.local/share/neutrino/ref/inkling2_mini_ud_iq4_xs", .{home}));

    const ref_mod = b.createModule(.{
        .root_source_file = b.path("tests/ref_experts.zig"),
        .target = ctx.target,
        .optimize = .ReleaseSafe,
        .imports = &.{
            .{ .name = "cuda", .module = ctx.cuda_mod },
            .{ .name = "engine", .module = ctx.engine_mod },
            .{ .name = "weights", .module = ctx.weights_mod },
            .{ .name = "validate", .module = ctx.validate_mod },
            .{ .name = "quant", .module = ctx.quant_mod },
            .{ .name = "runtime", .module = ctx.runtime_mod },
            .{ .name = "models", .module = ctx.models_mod },
        },
    });
    ref_mod.addOptions("ref_options", ref_options);
    ref_mod.addAnonymousImport("kernels_ptx", .{ .root_source_file = ctx.model_kernels.ptx_expert_probe });
    const ref_test = b.addTest(.{ .name = "ref-experts", .root_module = ref_mod });
    const test_ref_step = b.step("test-ref", "Run Inkling tests against the real weights and the reference dumps (GPU)");
    test_ref_step.dependOn(&b.addRunArtifact(ref_test).step);
    if (std.mem.eql(u8, ctx.target_model, "inkling2_mini")) ctx.test_step.dependOn(&ref_test.step);

    const Harness = struct { name: []const u8, step: []const u8, about: []const u8, model: []const u8, images: []const std.Build.LazyPath, in_test_ref: bool };
    for ([_]Harness{
        .{ .name = "ref-layer", .step = "test-layer", .about = "Inkling first layer against the reference dumps (GPU)", .model = "inkling_first_layer", .images = ctx.model_kernels.images_first_layer, .in_test_ref = true },
        .{ .name = "ref-model", .step = "test-inkling", .about = "Whole Inkling model against the reference dumps (GPU, 17.5 GiB)", .model = "inkling2_mini", .images = ctx.model_kernels.images_model, .in_test_ref = false },
        .{ .name = "qwen4-layer", .step = "test-qwen4-layer", .about = "Qwen4 first layer (blk.0) against the reference dumps", .model = "qwen4_first_layer", .images = ctx.model_kernels.images_qwen4_first_layer, .in_test_ref = false },
        .{ .name = "qwen4-model", .step = "test-qwen4", .about = "Whole Qwen4-35B-A3B model against the reference dumps", .model = "qwen4_35b_a3b", .images = ctx.model_kernels.images_qwen4_model, .in_test_ref = false },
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
            .target = ctx.target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "cuda", .module = ctx.cuda_mod },
                .{ .name = "engine", .module = ctx.engine_mod },
                .{ .name = "weights", .module = ctx.weights_mod },
                .{ .name = "validate", .module = ctx.validate_mod },
                .{ .name = "runtime", .module = ctx.runtime_mod },
                .{ .name = "models", .module = ctx.models_mod },
            },
        });
        harness_mod.addOptions("ref_options", ref_options);
        harness_mod.addOptions("harness_options", harness_options);
        harness_mod.addImport("kernel_images", nvptx.imagesModule(b, harness.model, harness.images));
        const harness_test = b.addTest(.{ .name = harness.name, .root_module = harness_mod });
        const harness_run = b.addRunArtifact(harness_test);
        harness_run.has_side_effects = true;
        b.step(harness.step, harness.about).dependOn(&harness_run.step);
        if (harness.in_test_ref) test_ref_step.dependOn(&harness_run.step);
        if (harness.in_test_ref and std.mem.eql(u8, ctx.target_model, "inkling2_mini")) ctx.test_step.dependOn(&harness_test.step);
    }

    // 5. Qwen4 GPU harnesses, audio backends, HTTP/SSE server, and QSA tracer.
    const mtp_options = b.addOptions();
    mtp_options.addOption([]const u8, "prompt", b.option([]const u8, "mtp-prompt", "Reference prompt to seed MTP speculative decoding (p1..p4, long1)") orelse "long1");
    mtp_options.addOption(u32, "prefill", b.option(u32, "mtp-prefill", "Prompt tokens to prefill before greedy generation") orelse 256);
    mtp_options.addOption(u32, "gen", b.option(u32, "mtp-gen", "Greedy tokens to generate and verify losslessly") orelse 128);
    mtp_options.addOption([]const u8, "ple", b.option([]const u8, "mtp-ple", "Host PLE Shard 2 backend: mmap (default), prefetch (MADV_WILLNEED), or direct (0-RAM O_DIRECT + io_uring QD=16)") orelse ctx.prof.mtp_ple orelse "mmap");

    const enable_stt = b.option(bool, "enable-stt", "Compile native NVPTX STT backend into neutrino-serve (#72, #73)") orelse ctx.prof.enable_stt orelse false;
    const enable_tts = b.option(bool, "enable-tts", "Compile native NVPTX TTS backend into neutrino-serve (#72, #74)") orelse ctx.prof.enable_tts orelse false;
    const audio_artifacts = audio_build.configure(
        b,
        ctx.target,
        ctx.gpu_target,
        ctx.aux_prim_mod,
        ctx.has_ptxas,
        ctx.use_cubin,
        enable_stt,
        enable_tts,
        ctx.cuda_mod,
        ctx.audio_mod,
    );
    if (audio_artifacts.assemble_stt_step) |stt_step| ctx.test_step.dependOn(stt_step);
    if (audio_artifacts.assemble_tts_step) |tts_step| ctx.test_step.dependOn(tts_step);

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

    const qwen4_main_imgs = nvptx.imagesModule(b, "qwen4_35b_a3b", ctx.model_kernels.images_qwen4_model);
    const qwen4_mtp_imgs = nvptx.imagesModule(b, "qwen4_mtp", ctx.model_kernels.images_qwen4_mtp);
    const qwen4_prefill_imgs = nvptx.imagesModule(b, "qwen4_prefill", ctx.model_kernels.images_qwen4_prefill);
    const qwen4_mtp_prefill_imgs = nvptx.imagesModule(b, "qwen4_mtp_prefill", ctx.model_kernels.images_qwen4_mtp_prefill);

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
    const core_imports = [_]std.Build.Module.Import{
        .{ .name = "cuda", .module = ctx.cuda_mod },
        .{ .name = "runtime", .module = ctx.runtime_mod },
        .{ .name = "engine", .module = ctx.engine_mod },
        .{ .name = "weights", .module = ctx.weights_mod },
        .{ .name = "validate", .module = ctx.validate_mod },
        .{ .name = "models", .module = ctx.models_mod },
    };
    for ([_]Qwen4TestSpec{
        .{ .name = "qwen4-mtp", .step = "test-qwen4-mtp", .about = "Verify and benchmark Qwen4 native MTP (blk.40) lossless speculative decoding (GPU)", .src = "tests/qwen4_mtp.zig", .imports = &core_imports, .has_mtp_opts = true, .img_mtp = true },
        .{ .name = "qwen4-dflash", .step = "test-qwen4-dflash", .about = "Verify and benchmark Qwen4 DFlash-2 W=8 lossless speculative decoding (GPU)", .src = "tests/qwen4_dflash.zig", .imports = &(core_imports ++ [_]std.Build.Module.Import{ .{ .name = "tokenizer", .module = ctx.tokenizer_mod }, .{ .name = "serve", .module = ctx.serve_mod } }) },
        .{ .name = "qwen4-prefill", .step = "test-qwen4-prefill", .about = "Verify and benchmark Qwen4 batched prefill (GPU)", .src = "tests/qwen4_prefill.zig", .imports = &core_imports, .img_mtp = true, .img_prefill = true, .img_mtp_prefill = true },
        .{ .name = "qwen4-kv2tier", .step = "test-qwen4-kv2tier", .about = "Verify 2-tier KV bit-exactness and benchmark 256k-1M decode (GPU)", .src = "tests/qwen4_kv2tier.zig", .imports = &core_imports },
        .{ .name = "qwen4-multiclient", .step = "test-qwen4-multiclient", .about = "Verify paged multi-client 1M ctx bit-exactness and free fork (GPU)", .src = "tests/qwen4_multiclient.zig", .imports = &(core_imports ++ [_]std.Build.Module.Import{ .{ .name = "model", .module = ctx.model_mod }, .{ .name = "blocks", .module = ctx.blocks_mod } }), .img_prefill = true },
        .{ .name = "qwen4-scheduler", .step = "test-qwen4-scheduler", .about = "Verify continuous batching scheduler (12 clients, CoW radix, swapOut, solo MTP) on GPU", .src = "tests/qwen4_scheduler.zig", .imports = &.{ .{ .name = "models", .module = ctx.models_mod }, .{ .name = "validate", .module = ctx.validate_mod }, .{ .name = "serve", .module = ctx.serve_mod } }, .img_mtp = true, .img_prefill = true },
        .{ .name = "qwen4-moe-trace", .step = "test-qwen4-moe-trace", .about = "Capture 2048-token Qwen4 MoE routing trace for #22 cache simulation (GPU)", .src = "tests/qwen4_moe_trace.zig", .imports = &core_imports },
        .{ .name = "qwen4-moe-cal", .step = "test-qwen4-moe-cal", .about = "Capture 2048-token disjoint Qwen4 MoE calibration activations + top-k for offline quantization (GPU)", .src = "tests/qwen4_moe_cal.zig", .imports = &(core_imports ++ [_]std.Build.Module.Import{.{ .name = "tokenizer", .module = ctx.tokenizer_mod }}) },
        .{ .name = "qwen4-ple-probe", .step = "test-qwen4-ple-probe", .about = "Experimental Qwen4-35B PLE gate, mHC RMS, and 3-arm NLL ablation probe (GPU)", .src = "tests/qwen4_ple_probe.zig", .imports = &(core_imports ++ [_]std.Build.Module.Import{.{ .name = "tokenizer", .module = ctx.tokenizer_mod }}) },
        .{ .name = "qwen4-elastic", .step = "test-qwen4-elastic", .about = "Verify dynamic elastic MoE VRAM shrink/grow bit-exactness and speed (GPU)", .src = "tests/qwen4_elastic.zig", .imports = &.{ .{ .name = "cuda", .module = ctx.cuda_mod }, .{ .name = "models", .module = ctx.models_mod }, .{ .name = "validate", .module = ctx.validate_mod }, .{ .name = "serve", .module = ctx.serve_mod } }, .img_prefill = true },
        .{ .name = "qwen4-vision", .step = "test-qwen4-vision", .about = "Validate Qwen4 ephemeral vision encoder + multimodal prefill/decode against llama.cpp (GPU)", .src = "tests/qwen4_vision.zig", .imports = &(core_imports ++ [_]std.Build.Module.Import{ .{ .name = "vision", .module = ctx.vision_mod }, .{ .name = "serve", .module = ctx.serve_mod }, .{ .name = "tokenizer", .module = ctx.tokenizer_mod } }), .img_prefill = true, .img_vision = true },
        .{ .name = "qwen4-tokenizer", .step = "test-qwen4-tokenizer", .about = "Validate GGUF BPE tokenizer round-trip against llama.cpp Qwen4 reference tokens", .src = "tests/tokenizer_qwen4.zig", .imports = &.{ .{ .name = "weights", .module = ctx.weights_mod }, .{ .name = "tokenizer", .module = ctx.tokenizer_mod }, .{ .name = "validate", .module = ctx.validate_mod } }, .img_main = false, .side_effects = false },
        .{ .name = "qwen4-prefix-cache", .step = "test-qwen4-prefix-cache", .about = "Verify exact hybrid prefix caching and TTFT speedup (GPU)", .src = "tests/qwen4_prefix_cache.zig", .imports = &.{.{ .name = "serve", .module = ctx.serve_mod }}, .has_ref = false, .has_serve_opts = true, .img_mtp = true, .img_prefill = true },
    }) |spec| {
        const mod = b.createModule(.{
            .root_source_file = b.path(spec.src),
            .target = ctx.target,
            .optimize = .ReleaseSafe,
            .imports = spec.imports,
        });
        if (spec.has_ref) mod.addOptions("ref_options", ref_options);
        if (spec.has_mtp_opts) mod.addOptions("mtp_options", mtp_options);
        if (spec.has_serve_opts) mod.addOptions("serve_options", serve_options);
        if (spec.img_vision) mod.addAnonymousImport("vision_kernel_image", .{ .root_source_file = ctx.vision_image });
        if (spec.img_main) mod.addImport("main_images", qwen4_main_imgs);
        if (spec.img_mtp) mod.addImport("mtp_images", qwen4_mtp_imgs);
        if (spec.img_prefill) mod.addImport("prefill_images", qwen4_prefill_imgs);
        if (spec.img_mtp_prefill) mod.addImport("mtp_prefill_images", qwen4_mtp_prefill_imgs);
        const run = b.addRunArtifact(b.addTest(.{ .name = spec.name, .root_module = mod }));
        if (spec.side_effects) run.has_side_effects = true;
        b.step(spec.step, spec.about).dependOn(&run.step);
    }

    // 6. OpenAI-compatible HTTP/SSE server (`neutrino-serve`).
    const strip_host = b.option(bool, "strip", "Strip debug info from neutrino-serve (~10s faster ReleaseSafe host builds, #64)") orelse false;
    const serve_exe_mod = b.createModule(.{
        .root_source_file = b.path("src/serve/main.zig"),
        .target = ctx.target,
        .optimize = ctx.serve_optimize,
        .strip = if (strip_host) true else null,
        .imports = &.{
            .{ .name = "serve", .module = ctx.serve_mod },
            .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
            .{ .name = "weights", .module = ctx.weights_mod },
            .{ .name = "vision", .module = ctx.vision_mod },
            .{ .name = "image_gen", .module = ctx.image_gen_mod },
            .{ .name = "audio", .module = ctx.audio_mod },
            .{ .name = "rag", .module = ctx.rag_mod },
            .{ .name = "guard", .module = ctx.guard_mod },
        },
    });
    serve_exe_mod.addOptions("serve_options", serve_options);
    serve_exe_mod.addAnonymousImport("vision_kernel_image", .{ .root_source_file = ctx.vision_image });
    serve_exe_mod.addAnonymousImport("image_gen_kernel_image", .{ .root_source_file = ctx.image_gen_image });
    serve_exe_mod.addAnonymousImport("jev_kernel_image", .{ .root_source_file = ctx.jev_image });
    serve_exe_mod.addAnonymousImport("rag_kernel_image", .{ .root_source_file = ctx.rag_image });
    if (audio_artifacts.stt_image) |stt_img| serve_exe_mod.addAnonymousImport("stt_kernel_image", .{ .root_source_file = stt_img });
    if (audio_artifacts.tts_image) |tts_img| serve_exe_mod.addAnonymousImport("tts_kernel_image", .{ .root_source_file = tts_img });
    serve_exe_mod.addImport("main_images", qwen4_main_imgs);
    serve_exe_mod.addImport("mtp_images", qwen4_mtp_imgs);
    serve_exe_mod.addImport("prefill_images", qwen4_prefill_imgs);
    if (!ctx.is_multi_client) serve_exe_mod.addImport("mtp_prefill_images", qwen4_mtp_prefill_imgs);

    const serve_exe = b.addExecutable(.{
        .name = "neutrino-serve",
        .root_module = serve_exe_mod,
        .use_llvm = true,
    });
    const install_serve = b.addInstallArtifact(serve_exe, .{});
    b.step("build-serve", "Build and install zig-out/bin/neutrino-serve (Qwen4 + MTP HTTP server)").dependOn(&install_serve.step);
    const serve_run = b.addRunArtifact(serve_exe);
    serve_run.step.dependOn(&install_serve.step);
    serve_run.addPassthruArgs();
    serve_run.has_side_effects = true;
    b.step("serve", "Run the OpenAI-compatible HTTP server (default port 8081)").dependOn(&serve_run.step);

    // 7. QSA sparse block access-pattern tracer (#6).
    const trace_qsa_mod = b.createModule(.{
        .root_source_file = b.path("tests/qwen4_qsa_trace.zig"),
        .target = ctx.target,
        .optimize = .ReleaseSafe,
        .imports = &.{
            .{ .name = "cuda", .module = ctx.cuda_mod },
            .{ .name = "models", .module = ctx.models_mod },
            .{ .name = "serve", .module = ctx.serve_mod },
            .{ .name = "tokenizer", .module = ctx.tokenizer_mod },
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

/// Registers `zig build fmt` and `zig build lint` (`zlinter`, 0 errors / 0 warnings).
pub fn addFmtAndLint(b: *std.Build) void {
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
        lint.addRule(.{ .builtin = .no_hidden_allocations }, .{ .severity = .@"error" });
        lint.addRule(.{ .builtin = .require_errdefer_dealloc }, .{ .severity = .@"error" });
        lint.addRule(.{ .builtin = .no_panic }, .{
            .severity = .@"error",
            .exclude_panic_with_content = &.{"OOM"},
        });
        lint.addRule(.{ .builtin = .no_literal_only_bool_expression }, .{ .severity = .@"error" });
        lint.addCustomRule("no_debug_print", b.path("build/lint_rules/no_debug_print.zig"), .{});
        lint.addCustomRule("no_host_global_vars", b.path("build/lint_rules/no_host_global_vars.zig"), .{});
        break :lint lint.build();
    });
}
