//! Quality-assurance build steps (`#108`): installs lightweight GPU test
//! binaries for `compute-sanitizer` (`build-gpu-qa`) and exposes `qa` / `qa-full`
//! steps without bloating `build.zig`.

const std = @import("std");

/// Registers `build-gpu-qa`, `qa`, and `qa-full` steps.
pub fn configure(
    b: *std.Build,
    levels_test: *std.Build.Step.Compile,
    barrier_test: *std.Build.Step.Compile,
) void {
    const build_gpu_qa = b.step(
        "build-gpu-qa",
        "Install lightweight GPU test binaries (gpu-levels, gpu-barrier) for compute-sanitizer",
    );
    build_gpu_qa.dependOn(&b.addInstallArtifact(levels_test, .{}).step);
    build_gpu_qa.dependOn(&b.addInstallArtifact(barrier_test, .{}).step);

    const qa_fast = b.addSystemCommand(&.{ "python3", "tools/qa.py", "--fast" });
    qa_fast.has_side_effects = true;
    qa_fast.addPassthruArgs();
    b.step("qa", "Run fast QA suite (lint, tests, Python checks, file budgets, light compile matrix)").dependOn(&qa_fast.step);

    const qa_full = b.addSystemCommand(&.{ "python3", "tools/qa.py", "--full" });
    qa_full.has_side_effects = true;
    qa_full.addPassthruArgs();
    b.step("qa-full", "Run full QA suite (fast checks + SASS spill budget + GPU compute-sanitizer)").dependOn(&qa_full.step);
}
