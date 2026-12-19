# neutrino

A learning project: build an LLM and multimodal GPU inference engine around
**fused kernels**, in pure Zig, on **one RTX 3090** (sm_86, 24 GB, 936 GB/s
HBM, PCIe Gen3 x16 ~12.7 GB/s, no FP4/FP8 hardware), and measure how close it
gets to the hardware limits.

The model is a pretext. The first target is **Inkling 2 Mini** (see
`docs/models/inkling-2-mini.md`), chosen because it is latency-bound: that is
where fusion matters most. The second (and active serving) target is
**Qwen4-35B-A3B** (`qwen4exp`, see `docs/models/qwen4-35b-a3b.md`), proving the
engine is generic across hybrid GDN + sparse QSA + MoE + PLE/Engram + native
MTP architectures. The third target is **NemoChonk-Nano-95B-A7B** (Mistral
Large 5 / `src/nemochonk/`), running a 95B native OCP `MXFP4` Shortcut-MoE +
GDP `H=3` + NoPE DSA `1M` (`SealKV`) + native MTP-3 model live on one 24 GiB
RTX 3090 — all complemented by native pure-Zig NVPTX multimodal auxiliary
engines (**Vision**, **STT**, **Streaming TTS**, **Audio Decision / Jev**, and
**Image Gen / Edit**) held at `0 MiB` VRAM at rest under `VramArbiter`.

`docs/STATE.md` says where the engine is now: speed, precision policy,
what is checked, open leads and decisions. Read it first and keep it true;
`docs/design/architecture.md` (Inkling) and `docs/design/qwen4-notebook.md`
(Qwen4) are the notebooks behind it. For quick agent setup/operation see
`docs/ai-onboarding.md`; for human-paced guides see `docs/onboarding/README.md`.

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
- **Prove fast, then specialize — with cheap guardrails on pass 1.** Move fast
  to prove a feature or engine end to end before deep optimisation; defer heavy
  specialisation to a measured second pass (tracked as a ticket), *but* apply
  cheap pass-1 hygiene (shared hooks, right allocator lifetime, no obvious
  `O(N²)` or per-token heap churn) so prototypes stay easy to harden.
- **Understand the hardware.** Read the SASS; know the bandwidth and latency
  budget of each kernel.
- **Keep `docs/STATE.md` and onboarding docs true on every milestone.** Closing a
  feature or perf ticket (`tools/ticket.py close`) includes updating
  `docs/STATE.md` (and `AGENTS.md`, `configs/serve.example.zon`,
  `docs/ai-onboarding.md`, `docs/onboarding/` whenever profiles, `-D` build
  options, `FileConfig` fields, or top-level `src/` subsystems change);
  `tools/doc_drift.py --strict` enforces alignment in `qa` / `pre-push`.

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
zig build                                    # build default target
zig build run -- …                           # run CLI info/tool
zig build test                               # unit tests (default / Qwen4 + serve + tokenizer)
zig build test -Dtarget-model=inkling2_mini  # unit tests + Inkling kernels
zig build lint                               # zlinter; must pass with 0 errors and 0 warnings
zig build fmt                                # format in place
zig build qa                                 # fast QA suite (lint, tests, py_lint, file budgets, light profile matrix)
zig build qa-full                            # full QA suite (+ SASS 0-spill budget + GPU compute-sanitizer)
zig build profiles                           # list ZON build profiles in profiles/
zig build build-serve -Dprofile=voice-1m     # build zig-out/bin/neutrino-serve (see profiles/)
zig build serve -Dprofile=solo-32k -- …      # build and launch OpenAI-compatible HTTP/SSE server
./zig-out/bin/neutrino-serve --config …      # launch single-model server (template: configs/serve.example.zon)
./zig-out/bin/neutrino-serve --daemon …      # launch Unified AI Daemon on :13703 (templates: configs/daemon.example.zon + configs/models.d/*.zon, systemd: configs/systemd/neutrino.service)
```

Key build options (combinable or selected via `-Dprofile=<name>`):
- `-Dtarget-model=<name>`: `toy` (default), `inkling2_mini`, `qwen4_35b_a3b`, `qwen4_mtp`, etc.
- `-Dprofile=<name>`: `full-1m`, `voice-1m`, `solo-32k`, `solo-1m`, `low-vram-elastic` (`profiles/*.zon`).
- `-Dact-bits=8|16`: activation quantisation (`16` default so Inkling fingerprints stay untouched; `8` for Qwen4 headline speed — see precision policy in `docs/STATE.md`).
- `-Dmax-rows=N`, `-Dmax-slots=N`, `-Dprefill-rows=N`, `-Dmax-ctx=N`: batching, multi-client slots (`> 1` selects `ContinuousScheduler`), batched prefill chunk cap, and context ceiling.
- `-Dkv-q8-0=true`, `-Dkv-q4-1=true` (SealKV `RHT256 + q4_1 + Sink16`), `-Dkv-host=true -Dkv-hot-blocks=N` (2-tier pinned host RAM + VRAM LRU).
- `-Delastic-vram=true`: elastic MoE expert offloading (`160 x 104 MiB` VRAM slabs + host mirror, `--auto-vram`, `--vram-ceiling`).
- `-Dmtp-head-q4k=true`, `-Dmtp-draft-vocab=N`: compact MTP draft LM head.
- `-Denable-stt=true`, `-Denable-tts=true`: compile native NVPTX STT (Cohere2) & TTS (VoXtream3+Mimi) backends into `neutrino-serve` (enabled in `voice-1m`).
- `-Dfast-host=true`: `.Debug` host binary while GPU NVPTX kernels stay `.ReleaseFast` (`~8.3 s` host iteration); `-Dstrip=true` strips debug info from ReleaseSafe `neutrino-serve` (`~23 s`).

GPU & reference harnesses (pass `-Dmodel=<gguf> -Dref=<ref_dir>` for Qwen4):
- Inkling: `test-barrier`, `test-layer`, `test-ref`, `test-inkling`.
- Qwen4: `test-qwen4-tokenizer`, `test-qwen4-layer`, `test-qwen4`, `test-qwen4-mtp`,
  `test-qwen4-prefill`, `test-qwen4-kv2tier`, `test-qwen4-prefix-cache`,
  `test-qwen4-multiclient`, `test-qwen4-scheduler`, `test-qwen4-elastic`,
  `test-qwen4-vision`.
- NemoChonk (Mistral Large 5 Nano 95B): `test-nemochonk`, `test-nemochonk-prefill`,
  `test-nemochonk-dsa` (`-Doptimize=ReleaseFast`), `test-nemochonk-dflash`,
  `test-nemochonk-vision`, `test-nemochonk-unit`, `sass-nemochonk`, `sass-pixtral_vision`.
- Muse-Glimmer-1.5-30B & DFlash-2: `test-glimmer`, `build-test-glimmer`,
  `test-glimmer-unit`, `sass-glimmer`, `sass-dflash`.
- Audio: `test-qwen4-stt` (`-Denable-stt=true`), `test-qwen4-tts`
  (`-Denable-tts=true`), `test-jev`.
- Image Gen: `test-image-gen-lot1`, `test-image-gen-vae`, `test-image-gen-dit`,
  `test-image-gen-e2e`, `test-ideogram46`.
- Local RAG & CPU Guard: `test-rag`, `test-rag-unit`, `sass-rag`, `test-guard`, `test-guard-unit`.

Tickets live in `.tickets/` and are managed with `tools/ticket.py` (`list`,
`show <id>`, `new`, `note <id>`, `close <id>`, `refs`, `check`). Git hooks in
`.githooks/` (`git config core.hooksPath .githooks`) run:
- `pre-commit`: `zig build lint` (**blocking, 0 errors & 0 warnings**, including
  `no_hidden_allocations`, `require_errdefer_dealloc`, `no_panic`,
  `no_literal_only_bool_expression`, and custom `no_debug_print` +
  `no_host_global_vars`), `tools/ticket.py check` (blocking), `zig build test`
  (blocking, including fuzz corpus + OOM failure injection + zero-alloc guards),
  `tools/py_lint.py` (blocking), and `tools/doc_drift.py --staged` (advisory).
- `pre-push`: `python3 tools/qa.py --fast --no-matrix` (lint, tickets, strict
  doc drift, Python lint, host file-size budget, and CPU/fuzz/OOM tests).
Use `zig build qa` (`tools/qa.py --fast`) for the lightweight profile compile
matrix (`voice-1m`, `solo-32k`, `inkling2_mini`), `tools/sass_budget.py` for
GPU-free 0-spill/0-stack/register checks, and `tools/gpu_sanitizer.py` for
VRAM-guarded `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`,
`synccheck`) on lightweight GPU harnesses (`zig build build-gpu-qa`). Run
`zig build fmt` before committing.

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
tools/check.py                   # lint, unit tests (default + inkling2_mini), Qwen4 tokenizer, then GPU checks for Inkling and Qwen4 against tests/fingerprints.json
tools/check.py --model qwen4     # Qwen4 suite only (p1, rows=4, mtp; add --full for long1@2112, prefill, scheduler)
tools/check.py --full            # also CPU twin, Inkling long1@2048, Qwen4 long1@2112, prefill, scheduler
tools/check.py mutate [NAME...]  # breaks the code on purpose (Inkling + Qwen4): every mutation must make a check fail
```

A harness prints a fingerprint of its logits and of its state. A change
meant to keep the bits must keep the recorded ones; one meant to move them
records new ones (`--record`) and says why. A check that has never been seen
to fail is not known to check anything: when adding one, break what it
guards and watch it fail (add the breakage to `mutate`).

## Performance methodology

- Know the ceiling: bytes read per token ÷ **936 GB/s** HBM for decode,
  host↔GPU transfers ÷ **~12.7 GB/s** (PCIe Gen3 x16 on this machine) for
  offload/DMA, and FLOPs ÷ Tensor Core throughput (~200 TOPS sustained INT8 at
  350 W TDP) for prefill/DiT. Report results as a fraction of it.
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

- `zig fmt` formatting; `zig build lint` clean of errors and warnings.
- Public functions: explicit error sets and a `///` doc comment.
- No hidden allocations: allocators are passed in. No global mutable state,
  except kernel shared-memory buffers.
- **Reuse shared plumbing on pass 1 (avoid copy-paste bridges).** Before adding
  a new auxiliary engine or stage, wire into shared hooks/loaders (`VramArbiter`,
  `weights.safetensors`, `cuda` transfers, shared device primitives) instead of
  duplicating ceiling checks or bridge structs. Split host files when they pass
  ~1,500 lines or mix 3+ responsibilities (never split hand-tuned SASS kernels
  without `tools/ptx_same.py`).
- **Match the Zig allocator to the lifetime:**
  - Per-request / per-call temporaries: `ArenaAllocator` (reuse with
    `.reset(.retain_capacity)` on workers/engines) rather than scattered
    `gpa.alloc` + `defer`.
  - Bounded hot formatting (SSE chunks, HTTP errors, small JSON, short chunks):
    stack `FixedBufferAllocator` / `StackFallbackAllocator`.
  - Inner decode, audio-frame, and token loops: **zero steady-state heap
    allocations** — pre-allocate ring/scratch buffers and reuse via
    `.clearRetainingCapacity()`.
  - Fixed-size large buffers (e.g. recurrent snapshots): single contiguous slab
    or pool rather than N small allocations.
- **Avoid obvious data-structure traps on pass 1; specialize on pass 2.** Don't
  introduce `O(N²)` rescans, `O(K)` linear rescans inside `O(V)` loops, or
  string-concat `StringHashMap` lookups in inner loops (prefer integer keys,
  heaps/bitsets, intrusive links, and SoA hot/cold splits once tables grow past
  a few hundred entries). Keep pass-1 structures simple when `N` is tiny, and
  log a measured follow-up ticket once the prototype proves out.
- **Logging:** use `std.log.scoped(.<subsystem>)` for all runtime diagnostics
  (never `std.debug.print` in server/engine code; reserve raw `stdout`/`stderr`
  for CLI usage, JSON/data stdout, and `-Dclock=true` harness tables).
- Comments explain *why*, with the measurement or reference behind a number.
- Commit messages: `[TAG] scope: summary`, with tags such as `[ADD]`, `[FIX]`,
  `[TUNE]`, `[PERF]`, `[DOC]`.

## Roadmap

Each step has a measurable exit criterion; do not start the next one before it
is met. Steps are generic; the first target model is where they are proven.

1. Module architecture and the comptime model-description format. *(Done)*
2. Reference harness: dump intermediate tensors and logits from the model's
   reference implementation for a fixed set of prompts. *(Done: Inkling + Qwen4)*
3. First hot kernel (NVFP4 MoE GEMV for Inkling; `IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`
   for Qwen4), validated and benchmarked against the reference engine. *(Done)*
4. One full block, unfused, matching the reference tensor by tensor. *(Done)*
5. Full decode, unfused, with CUDA graphs: KL-validated, at least as fast as the
   reference engine. *(Done)*
6. Progressive fusion, then a persistent megakernel, measured at every step
   (kernels per token, fraction of the bandwidth ceiling). *(Done: Inkling
   closed at 98 tok/s = 1.65x llama.cpp; Qwen4 fused via atomic last-CTA
   epilogues at 601 launches/tok)*
7. Prefill, speculative decoding, OpenAI-compatible server. *(Done on Qwen4:
   4,591 tok/s batched prefill, native `blk.40` MTP up to 343 tok/s, continuous
   batching 1M ctx + Elastic VRAM + Tool Calling HTTP/SSE server; Inkling has
   multi-row passes and stand-in draft transactions)*
8. A second model, to prove the engine is generic. *(Done: Qwen4-35B-A3B on the
   same engine, `ServeSpec`, and reusable `src/blocks/ops/`)*
9. Native multimodal auxiliary engines (`0 MiB` VRAM at rest under
   `VramArbiter`). *(Done: INT8 `RHT128` Vision, Cohere2 STT, word-in/frame-out
   VoXtream3+Mimi TTS, `9.7 ms` Qwen-Audio-3.1-Jev-Tiny, and `int8_convrot`
   Qwen-Image-2.1 + Ideogram 4.6)*
10. Third LLM architecture — 95B hybrid GPU/CPU `MXFP4` (`NemoChonk-Nano-95B-A7B`,
    Mistral Large 5). *(Done: `112–123.6 tok/s` lossless MTP-2/Adaptive prose,
    `110.9 tok/s` code, `1,404 tok/s` `IMMA.16832` prefill, `52.4–59.7 tok/s`
    @ `1M` ctx all-in-VRAM via `SealKV` + DSA Lightning Indexer, W-TinyLFU +
    zero-stall async swap + `silent`/`balanced`/`max` CPU budgets, live
    `neutrino-serve` HTTP/SSE + Tekken v15 tool calling + `VramArbiter`)*
