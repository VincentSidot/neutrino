# 05 — Development Guide

> For contributors modifying `neutrino`'s host code, scheduler, or NVPTX kernels.
> Read [AGENTS.md](../../AGENTS.md), [docs/STATE.md](../STATE.md), and design notebooks ([qwen4-notebook.md](../design/qwen4-notebook.md), [architecture.md](../design/architecture.md)) before making architectural changes.

---

## 1. Module Architecture

`build.zig` enforces strict import boundaries between shared host+device modules, host runtime/server modules, and self-contained auxiliary engines:

```text
src/
├── quant/        # Shared (host+GPU): IQ4_XS, Q4_K, Q5_K, Q6_K, NVFP4, MXFP4, SealKV block formats
├── mathx/        # Shared (host+GPU): math primitives
├── model/        # Shared (host+GPU): comptime model-as-data descriptors
├── runtime/      # Shared (host+GPU): tensor layouts, state rings, execution plans
├── blocks/       # Shared (host+GPU): comptime model blocks (ops/, qwen4/, inkling/)
├── models/       # Shared (host+GPU): model wiring (toy, inkling2_mini, qwen4_35b_a3b, qwen4_mtp)
├── kernels/      # Device NVPTX primitives (prim.zig) and kernel entry points
├── cuda/         # Host: libcuda Driver API wrapper
├── weights/      # Host: GGUF / Safetensors / PLE loaders
├── tokenizer/    # Host: GGUF BPE + Tekken v15 JSON tokenizers & chat templates
├── engine/       # Host: execution driver & CUDA graphs
├── bench/        # Host: microbenchmark & clock-table helpers
├── validate/     # Host: KL/top-1/fingerprint numerical validation helpers
├── serve/        # Host: HTTP/SSE server, ContinuousScheduler(Spec), VramArbiter, ElasticExpertPool, Radix/L3 KV
├── l3_cache/     # Host: Shared L3 NVMe KV disk-cache engine (atomic scatter-gather I/O, CheckpointStore, LRU/pin/evict)
├── nemochonk/    # Self-contained Mistral Large 5 / NemoChonk-Nano-95B-A7B hybrid GPU/CPU MXFP4 engine (kernels.zig)
├── glimmer/      # Self-contained Muse-Glimmer-1.5-30B dense QAT INT4 Q4_K + 1M SealKV engine (kernels.zig)
├── dflash/       # Generic 5-layer DFlash-2 block-diffusion speculative drafter & Tree-DFlash2 selector (kernels.zig)
├── vision/       # Self-contained INT8 RHT128 ViT encoder (host + kernels.zig)
├── audio/        # Self-contained STT (stt/), Streaming TTS (tts/), Audio Decide (jev/)
├── image_gen/    # Self-contained ephemeral DiT/VAE/TE pipeline (Qwen-Image-2.1, Ideogram 4.6)
├── rag/          # Self-contained NVPTX Qwen3-0.6B local RAG (Embeddings & Rerank, 0 MiB at rest under VramArbiter)
└── guard/        # Self-contained CPU DeBERTa-v2/v3 indirect prompt-injection scanner (0 MiB VRAM)
```

Keep model-specific logic inside `src/models/` and `src/blocks/<model>/`. New auxiliary engines must integrate with `VramArbiter`, `weights`, and `cuda` rather than duplicating plumbing.

---

## 2. Developer Setup

```sh
git config core.hooksPath .githooks   # enable pre-commit + pre-push hooks
python3 tools/ticket.py list          # active tickets in .tickets/
zig build build-serve -Dprofile=solo-32k -Dfast-host=true   # ~8 s host iteration
```

- `pre-commit`: `zig build lint` (0 warnings), `tools/ticket.py check`, `zig build test`, `tools/py_lint.py`, advisory `tools/doc_drift.py --staged`.
- `pre-push`: `python3 tools/qa.py --fast --no-matrix`.

---

## 3. Non-Negotiable Engineering Rules

### Lint, API & File Budgets
- `zig build fmt` before commit; `zig build lint` (`zlinter`) must exit 0 with **0 errors & 0 warnings**:
  `no_hidden_allocations`, `require_errdefer_dealloc`, `no_panic` (except `OOM`), `no_literal_only_bool_expression`, `require_doc_comment` (`///` on public APIs), `no_inferred_error_unions`, plus custom `no_debug_print` (`std.log.scoped(.<subsystem>)` only) and `no_host_global_vars`.
- Host files `<= 1,500` lines (`tools/qa.py`). Never split hand-tuned SASS kernels without proving 0 PTX diff (`tools/ptx_same.py`).

### Allocator Lifetimes
- Per-request / per-call temporaries: `ArenaAllocator` (`.reset(.retain_capacity)`).
- Bounded hot formatting (SSE chunks, HTTP errors, small JSON): stack `FixedBufferAllocator` / `StackFallbackAllocator`.
- Inner decode, audio-frame, and token loops: **zero steady-state heap allocations** (pre-allocated rings/scratch reused via `.clearRetainingCapacity()`).
- Fixed large buffers: single contiguous slab/pool.

### NVPTX Kernel Discipline (Zig `0.17.1`)
- Zig `0.17` disables LLVM loop vectorisation: vectorise loads manually (`@Vector` / wide integer loads) and verify `LDG.E.128` in SASS.
- Strict IEEE floats: use `@mulAdd` or `@setFloatMode(.optimized)` for FMA.
- **Integer narrowing trap:** `@min(x, comptime_bound)` narrows to e.g. `u10` and overflows silently in kernels. Cast explicitly (`@as(u32, @min(...))`) before arithmetic.
- **0 register spills / 0 stack** on hot kernels (`python3 tools/sass_budget.py`).
- **0 PTX diff** on untouched LLM kernels (`python3 tools/ptx_same.py <commit>`).

### VRAM Ceiling (`<= 22 GiB`)
- Size prompt-dependent buffers for worst-case upfront; keep auxiliary engines at `0 MiB` at rest under `VramArbiter`.

---

## 4. Correctness, Profiling & QA

**Correct before fast:** every numerical or kernel change must maintain KL/top-1 parity against reference dumps:

```sh
python3 tools/check.py                 # lint + CPU tests + Inkling & Qwen4 GPU fingerprints
python3 tools/check.py mutate          # verify mutations fail their checks
```

**Paired benchmarking (always record SM clock & temperature; never compare single cold runs):**

```sh
python3 tools/bench.py build baseline -Dprofile=solo-32k
python3 tools/bench.py build candidate -Dprofile=solo-32k
python3 tools/bench.py ab zig-out/bench/baseline zig-out/bench/candidate
```

Additional tools (full index in [docs/tooling/README.md](../tooling/README.md)):
- `tools/bench.py trace TAG BIN` · `tools/budget.py TABLE` · `tools/clock_table.py LOG MHZ`
- `tools/kernels.py {occupancy,pressure,lines}` · `tools/sass_kernel.py` · `tools/sass_budget.py` · `tools/ptx_same.py`
- `tools/gpu_sanitizer.py` (`memcheck`, `racecheck`, `initcheck`, `synccheck`)

**QA & Docs:**
- `zig build qa` (fast suite + profile matrix) / `zig build qa-full` (+ SASS budget + GPU sanitizer).
- Close tickets with `python3 tools/ticket.py close <id>` and update `docs/STATE.md` / onboarding docs (`python3 tools/doc_drift.py --strict`).
- Commit format: `[TAG] scope: summary` (`[ADD]`, `[FIX]`, `[TUNE]`, `[PERF]`, `[DOC]`).
