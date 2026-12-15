# 05 — Development Onboarding

> This document is for **contributors and engineers** modifying `neutrino`'s host code, HTTP server, scheduler, or NVPTX kernels.
> If you only want to install, build, and run `neutrino-serve`, see [01 — Setup From Scratch](01-setup-from-scratch.md) through [04 — Usage & Testing](04-usage-and-testing.md).

Before writing code, read:
- [AGENTS.md](../../AGENTS.md) — full command reference, kernel guidelines, and rules.
- [docs/STATE.md](../STATE.md) — current performance numbers, precision policy, and open leads.
- [docs/design/qwen4-notebook.md](../design/qwen4-notebook.md) and [docs/design/architecture.md](../design/architecture.md) — design notebooks.

---

## 1. Repository Architecture

`build.zig` enforces strict module import boundaries between shared host/device code, host-only runtime/server code, and auxiliary engines:

```text
src/
├── quant/        # Shared (host+GPU): quantization block formats (IQ4_XS, Q4_K, Q5_K, Q6_K, NVFP4, SealKV)
├── mathx/        # Shared (host+GPU): math helpers
├── model/        # Shared (host+GPU): comptime model-as-data descriptors
├── runtime/      # Shared (host+GPU): tensor layouts, state rings, plan descriptors
├── blocks/       # Shared (host+GPU): comptime model blocks (ops/, qwen4/, inkling/)
├── models/       # Shared (host+GPU): concrete model wiring (toy, inkling2_mini, qwen4_35b_a3b, qwen4_mtp)
├── kernels/      # Device NVPTX primitives (prim.zig) and kernel entry points
├── cuda/         # Host: libcuda Driver API wrapper
├── weights/      # Host: GGUF / Safetensors / PLE loaders
├── tokenizer/    # Host: GGUF BPE tokenizer & chat templates
├── engine/       # Host: execution driver & CUDA graphs
├── bench/        # Host: microbenchmark & clock-table helpers
├── validate/     # Host: KL/top-1/fingerprint numerical validation helpers
├── serve/        # Host: HTTP/SSE server, ContinuousScheduler(Spec), VramArbiter, ElasticExpertPool, Radix/L3 KV
├── vision/       # Self-contained INT8 RHT128 ViT encoder (host + kernels.zig)
├── audio/        # Self-contained STT (stt/), Streaming TTS (tts/), Audio Decide (jev/)
└── image_gen/    # Self-contained ephemeral DiT/VAE/TE pipeline (Qwen-Image-2.1, Ideogram 4.6)
```

**Design principle — Generic engine, model as data:** Never leak model-specific logic outside `src/models/` and `src/blocks/<model>/`. New auxiliary engines must wire into shared plumbing (`VramArbiter`, `weights`, `cuda`) rather than copy-pasting bridges.

---

## 2. First-Time Developer Setup

1. Enable repository git hooks once:
   ```sh
   git config core.hooksPath .githooks
   ```
   - `pre-commit` enforces: `zig build lint` (**0 errors, 0 warnings**), `tools/ticket.py check`, `zig build test`, `tools/py_lint.py`, and advisory `tools/doc_drift.py --staged`.
   - `pre-push` enforces: `python3 tools/qa.py --fast --no-matrix`.

2. Check open tickets:
   ```sh
   python3 tools/ticket.py list
   python3 tools/ticket.py show <id>
   ```

3. Use `-Dfast-host=true` during host-side iteration (`~8 s` rebuilds while GPU kernels stay `.ReleaseFast`):
   ```sh
   zig build build-serve -Dprofile=solo-32k -Dfast-host=true
   ```

---

## 3. Non-Negotiable Engineering Rules

### Lint, Formatting & File Budgets
- Run `zig build fmt` before committing.
- `zig build lint` (`zlinter`) must pass with **0 errors and 0 warnings**. Enforced rules include:
  - `no_hidden_allocations`, `require_errdefer_dealloc`, `no_panic` (except `OOM`), `no_literal_only_bool_expression`
  - `require_doc_comment` (`///` on all public APIs) and explicit error sets (`no_inferred_error_unions`)
  - Custom rules: `no_debug_print` (use `std.log.scoped(.<subsystem>)`), `no_host_global_vars`
- **Host file budget:** Keep host `.zig` files `<= 1,500` lines (enforced by `tools/qa.py`). Never split hand-tuned SASS kernels without proving 0 PTX diff via `tools/ptx_same.py`.

### Allocator Discipline
Match the Zig allocator to the lifetime:
- **Per-request / per-call temporaries:** `ArenaAllocator` (reused with `.reset(.retain_capacity)`).
- **Bounded hot formatting (SSE chunks, HTTP errors, small JSON):** stack `FixedBufferAllocator` / `StackFallbackAllocator`.
- **Inner decode, audio-frame, and token loops:** **zero steady-state heap allocations** (pre-allocate and reuse via `.clearRetainingCapacity()`).
- **Large fixed buffers:** single contiguous slab/pool rather than `N` small allocations.

### GPU Kernel Rules (Zig `0.17.1` NVPTX)
- **No auto-vectorisation:** Zig `0.17` disables LLVM loop vectorisation — vectorise loads by hand (`@Vector` / wide integer loads) and verify `LDG.E.128` in SASS.
- **Strict IEEE floats:** `a * b + c` emits `FMUL` + `FADD`; use `@mulAdd` or `@setFloatMode(.optimized)` where FMA is intended.
- **Integer narrowing trap:** `@min(x, comptime_bound)` narrows to the smallest integer type (e.g. `u10`), which overflows silently in kernels. Always cast explicitly (`@as(u32, @min(...))`) before arithmetic.
- **Zero register spills:** Hot kernels must assemble with **0 spills / 0 stack** (`python3 tools/sass_budget.py`).
- **Zero PTX drift on untouched kernels:** Verify with `python3 tools/ptx_same.py <commit>`.

### Machine Safety (`<= 22 GiB` VRAM)
- Size buffers for worst-case prompts up front, never idle.
- Auxiliary engines must stay at `0 MiB` VRAM at rest and register with `VramArbiter`.
- Long/experimental GPU runs must run under VRAM watchdogs and timeouts.

---

## 4. Correctness & Mutation Testing

**Correct before fast.** Every numerical or kernel change must keep or improve KL divergence and top-1 agreement against the reference dumps:

```sh
python3 tools/check.py                 # lint + CPU tests + Inkling & Qwen4 GPU fingerprints
python3 tools/check.py --model qwen4   # Qwen4 suite only (add --full for long1@2112, prefill, scheduler)
python3 tools/check.py mutate          # intentionally break code to verify checks actually catch bugs
```

- A change meant to preserve bits must match `tests/fingerprints.json`.
- A change intentionally moving bits must update fingerprints (`--record`) and explain why in the commit/ticket.

---

## 5. Performance Methodology & Profiling Tools

Never trust a single build's first run (the RTX 3090 throttles from 1950 MHz down to 600 MHz when hot). Always record SM clock & temperature and compare two binaries in alternating order:

```sh
python3 tools/bench.py build baseline -Dprofile=solo-32k
python3 tools/bench.py build candidate -Dprofile=solo-32k
python3 tools/bench.py ab zig-out/bench/baseline zig-out/bench/candidate
```

Other profiling & SASS inspection tools:
```sh
python3 tools/bench.py trace TAG BIN             # per-operation nsys table
python3 tools/budget.py TABLE                    # time vs bytes read (distance to 936 GB/s ceiling)
python3 tools/kernels.py occupancy               # registers, CTAs/SM, threads/SM
python3 tools/kernels.py pressure SYMBOL         # peak live register pressure
python3 tools/kernels.py lines                   # SASS annotated with Zig source lines
python3 tools/sass_budget.py                     # GPU-free 0-spill / 0-stack / register check
python3 tools/ptx_same.py HEAD                   # verify 0 PTX diff on untouched kernels
python3 tools/gpu_sanitizer.py                   # VRAM-guarded compute-sanitizer (memcheck/racecheck/initcheck/synccheck)
```

---

## 6. QA, Tickets & Commits

- **QA before opening/merging changes:**
  - `zig build qa` — fast QA (lint, unit/fuzz/OOM tests, Python lint, file budgets, light profile compile matrix).
  - `zig build qa-full` — adds SASS 0-spill budget and GPU `compute-sanitizer`.
- **Tickets & `docs/STATE.md`:**
  - Manage tickets with `python3 tools/ticket.py {new,note,close}`.
  - Closing a feature or perf ticket includes updating `docs/STATE.md` (and `AGENTS.md` if commands/profiles changed). Verify with `python3 tools/doc_drift.py --strict`.
- **Commit messages:** `[TAG] scope: summary` (`[ADD]`, `[FIX]`, `[TUNE]`, `[PERF]`, `[DOC]`).
