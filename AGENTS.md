# neutrino

A learning project: build an LLM inference engine around **fused kernels and a
persistent megakernel**, in pure Zig, on **one RTX 3090** (sm_86, 24 GB,
936 GB/s, no FP4/FP8 hardware), and measure how close it gets to the hardware
limits.

The model is a pretext. The first target is Inkling 2 Mini (see
`docs/models/inkling-2-mini.md`), chosen because it is latency-bound: that is
where fusion matters most. Later models must fit the same engine.

`docs/STATE.md` says where the engine is now: speed, where a token's time
goes, what is checked, open leads and decisions. Read it first and keep it
true; `docs/design/architecture.md` is the notebook behind it.

Kernels are written in Zig and compiled through Zig's NVPTX backend
(Zig → PTX → SASS). The host side is Zig on the CUDA Driver API (`libcuda`).
No CUDA C++, no `nvcc` in the build.

## What we are trying to learn

- How far fusion goes: from one kernel per operation, to fused blocks, to a
  single persistent kernel running a whole decode step.
- Where the time goes on a small-batch decode: launch gaps, kernel ramp-up and
  tail, memory traffic, synchronisation.
- How to keep a hand-fused engine numerically correct.
- How speculation multiplies the gain once the engine is latency-optimal.

## Principles

- **Generic engine, model as data.** A model is described at `comptime` as a
  sequence of blocks; the schedule (and eventually the megakernel) is generated
  from that description. Adding a model means writing its missing blocks and its
  description, not forking the engine. Nothing model-specific outside the model
  description and its blocks.
- **Measure, then optimise.** Every step has a number before and after.
- **Correct before fast.** Every optimisation re-runs the correctness checks.
- **Understand the hardware.** Read the SASS; know the bandwidth and latency
  budget of each kernel.

## Commands

Zig 0.17.1 is required (`minimum_zig_version` in `build.zig.zon`; `.zvm` pins it
for the zvm launcher). Use whatever `zig` is on PATH; do not hard-code a path to
a zig binary in scripts or hooks.

**zvm trap:** the zvm launcher picks the Zig version from the `.zvm` file of the
*current directory*. Outside the repo (a scratch directory, `/tmp`) `zig` may be
another version: on this machine it falls back to 0.16.0, which fails on kernels
with `LLVM ERROR: NVPTX aliasee must be a non-kernel function definition`. Run
`zig` from the repo root, or copy `.zvm` next to any experiment done elsewhere,
and check `zig version` before trusting a compile error.

```sh
zig build            # build
zig build run -- …   # run
zig build test       # unit tests
zig build lint       # zlinter; must pass (warnings allowed, errors not)
zig build fmt        # format in place
```

A git pre-commit hook (`.githooks/pre-commit`) runs `zig build lint` (advisory:
errors are reported, the commit goes through) then `zig build test` (blocking).
Enable it once per clone with `git config core.hooksPath .githooks`; it uses
`zig` from PATH, or `$ZIG` if set. Run `zig build fmt` before committing.

The harnesses embed kernels assembled by `ptxas` when it is installed
(`-Dcubin=false` embeds PTX for the driver to JIT at first load instead).

CUDA tools (toolkit 13.4 in `/opt/cuda/bin`, profilers in `/usr/bin`):
`ptxas`, `cuobjdump -sass`, `nvdisasm`, `compute-sanitizer`, `nsys`, `ncu`.

## Correctness

Each supported model has a numerical reference (for the first target,
llama.cpp on the same GGUF; see its model doc). Nothing gets optimised before it
matches it.

1. Every kernel has a unit test against a CPU or reference result.
2. Every block is checked tensor by tensor against dumps from the reference.
3. End to end: KL divergence and top-1 agreement on logits, plus perplexity.
4. Every optimisation step re-runs the end-to-end check. A faster engine with a
   worse KL is a regression.

Silent numerical bugs (a wrong scale, a wrong layout, a wrong index) are the
main risk: they produce plausible-looking garbage with no error.

```sh
tools/check.py           # lint, unit tests, then on the card the barrier's stress test and the fused plan against tests/fingerprints.json
tools/check.py --full    # also the CPU twin (level 0 and the fused plan) and the long prompt
tools/check.py mutate    # breaks the code on purpose: every mutation must make a check fail
```

A harness prints a fingerprint of its logits and of its state. A change
meant to keep the bits must keep the recorded ones; one meant to move them
records new ones (`--record`) and says why. A check that has never been seen
to fail is not known to check anything: when adding one, break what it
guards and watch it fail (add the breakage to `mutate`).

## Performance methodology

- Know the ceiling: bytes read per token ÷ 936 GB/s for decode, FLOPs ÷ tensor
  throughput for prefill. Report results as a fraction of it.
- Report decode tok/s and prefill tok/s separately, with the context length.
- **Always record the GPU SM clock and temperature.** This card throttles
  (1800-1950 MHz normally, as low as 600 MHz when hot), and tok/s tracks the
  clock. Compare configurations in pairs, alternating the order.
- Count kernels per token with `nsys`; it is the metric fusion moves.
- Read the SASS of every hot kernel: vectorised loads (`LDG.E.128`), tensor-core
  ops (`HMMA`/`IMMA`) or `IDP4A` where expected, no register spills
  (`STL`/`LDL`).

Tools for it, all run from the repository root (each has its usage in its
docstring; files go to `zig-out/bench/` and `zig-out/lines/`):

```sh
tools/bench.py build TAG <zig options>   # build the whole-model harness once, keep its binary
tools/bench.py ab BIN_A BIN_B            # run two binaries in turn, under the VRAM guard: the verdict
tools/bench.py trace TAG BIN             # per-operation table of an nsys trace
tools/budget.py TABLE                    # time against bytes read, post by post: the distance to the ceiling
tools/kernels.py occupancy               # registers of each kernel, CTAs and threads an SM holds of it
tools/ptx_same.py COMMIT                 # whether a change left the kernels' PTX as it was at COMMIT
tools/gguf_list.py FILE [--meta]         # the metadata and the tensors of a GGUF file, from its header
tools/kernels.py pressure SYMBOL         # where a kernel needs the most registers at once, and for what
tools/trace_medians.py SQLITE KERNELS RE # medians of kernel durations in a trace: what a busy card does not move
tools/kernels.py lines                   # machine code annotated with source lines; then `show SYMBOL`
tools/sass_kernel.py LISTING --symbol S  # instruction mix, loops, load waves of a kernel
tools/clock_table.py LOG MHZ             # time of every stage inside its kernel (-Dclock=true)
```

A full rebuild and run of the whole-model harness is 72 s (kernels 15 s,
`ptxas` 4 s, host 29 s, run 22 s; 2026-11-24). Compare two versions with
`bench.py ab`, not with two builds' first runs. An estimate is a hypothesis:
state the cheapest measurement that could refute it and make that one first.

## Zig on the GPU (0.17.1)

- Target: `-target nvptx64-cuda -mcpu=sm_86`. Kernels are
  `export fn name(...) callconv(.kernel) void` (0.16 rejected this with
  "NVPTX aliasee must be a non-kernel function"; 0.17.1 is fine).
- Builtins: `@workGroupId`, `@workItemId`, `@workGroupSize`; shared memory via
  `addrspace(.shared)`.
- Zig 0.17 **disables LLVM loop vectorisation**: vectorise loads by hand
  (`@Vector`, wide integer loads of packed data).
- Floats are strict IEEE: `a * b + c` gives `FMUL` + `FADD`. Use `@mulAdd` or
  `@setFloatMode(.optimized)` where fusion is wanted.
- Warp shuffles, `mma.sync`, `ldmatrix`, `cp.async`, grid-wide synchronisation:
  inline PTX through `asm volatile`.
- **Integer narrowing trap:** `@min(x, comptime_bound)` returns the narrowest
  type that holds the bound (`@min(pos, 1023)` is a `u10`), and arithmetic on
  it overflows silently in kernels, which have no safety checks. Convert
  explicitly (`@as(u32, @min(...))`) before adding or multiplying. The CPU twin
  is built in ReleaseSafe by the reference harness to catch this class of bug.
- Existing Zig/CUDA projects to learn from: `coderonion/zcuda` (validated on
  sm_86), `zig-ecosystem/zoxide`, `TheBCann/zig_cuda`.

## Machine safety

The GPU also drives the desktop (Hyprland). Breaking it means a reboot.

- **Keep total VRAM at or below ~22 GiB, peak included.** Buffers that grow with
  the prompt must be sized for the worst case, not idle.
- A llama.cpp router (`llamacpp@router.service`, port 8080) may hold a model in
  VRAM. Check `nvidia-smi` first; unload with
  `curl -X POST http://127.0.0.1:8080/models/unload -d '{"model":"<id>"}'`.
  Never stop or modify the user's services.
- Long or experimental GPU runs get a watchdog that kills the process if VRAM
  passes the limit, and a timeout so a hung kernel cannot hold the card.

## Code conventions

- `zig fmt` formatting; `zig build lint` clean of errors.
- Public functions: explicit error sets and a `///` doc comment.
- No hidden allocations: allocators are passed in. No global mutable state,
  except kernel shared-memory buffers.
- Comments explain *why*, with the measurement or reference behind a number.
- Commit messages: `[TAG] scope: summary`, with tags such as `[ADD]`, `[FIX]`,
  `[TUNE]`, `[PERF]`, `[DOC]`.

## Roadmap

Each step has a measurable exit criterion; do not start the next one before it
is met. Steps are generic; the first target model is where they are proven.

1. Module architecture and the comptime model-description format.
2. Reference harness: dump intermediate tensors and logits from the model's
   reference implementation for a fixed set of prompts.
3. First hot kernel (for Inkling: the NVFP4 MoE GEMV), validated and benchmarked
   against the reference engine's equivalent kernel.
4. One full block, unfused, matching the reference tensor by tensor.
5. Full decode, unfused, with CUDA graphs: KL-validated, at least as fast as the
   reference engine.
6. Progressive fusion, then a persistent megakernel, measured at every step
   (kernels per token, fraction of the bandwidth ceiling).
7. Prefill, speculative decoding, OpenAI-compatible server.
8. A second model, to prove the engine is generic.
