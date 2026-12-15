# `neutrino` — Tooling Reference

Succinct index of scripts and utilities under `tools/`. Run all commands from the repository root.

---

## QA, Correctness & Drift

| Tool | Purpose | Usage |
|---|---|---|
| `tools/qa.py` | Tiered QA runner (`lint`, `ticket`, `doc_drift`, `py_lint`, file budgets, tests, profile matrix; `--full` adds SASS + sanitizer) | `python3 tools/qa.py [--fast \| --full] [--no-matrix]` |
| `tools/check.py` | End-to-end numerical fingerprint suite (Inkling + Qwen4) and mutation verification | `python3 tools/check.py [--model qwen4\|inkling\|all] [--full] [--record]` · `check.py mutate [NAME...]` |
| `tools/doc_drift.py` | Checks `STATE.md`, `AGENTS.md`, `serve.example.zon`, and onboarding docs against code | `python3 tools/doc_drift.py [--strict \| --staged]` |
| `tools/py_lint.py` | Python lint (`ruff` if installed, else zero-dep stdlib AST checks) | `python3 tools/py_lint.py [PATH...]` |
| `tools/gpu_sanitizer.py` | VRAM-guarded NVIDIA `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) | `python3 tools/gpu_sanitizer.py [--target levels\|barrier\|all] [--all-tools]` |
| `tools/nll_compare.py` | Perplexity / per-position NLL comparison against reference `nll.bin` | `python3 tools/nll_compare.py harness.log ref/nll.bin` |

---

## SASS, PTX & Kernel Inspection

| Tool | Purpose | Usage |
|---|---|---|
| `tools/sass_budget.py` | GPU-free static gate: 0 register spills (`STL`/`LDL`), `STACK:0`, `LOCAL:0`, register ceilings | `python3 tools/sass_budget.py [--model qwen4_35b_a3b] [--zig "-Dact-bits=8"]` |
| `tools/ptx_same.py` | Verifies 0 PTX diff against a git commit for untouched kernels | `python3 tools/ptx_same.py COMMIT [zig build opts...]` |
| `tools/kernels.py` | Source-annotated SASS (`lines`), per-kernel view (`show`), `occupancy`, `pressure`, `diff` | `python3 tools/kernels.py {lines\|show\|occupancy\|pressure\|diff} ...` |
| `tools/sass_kernel.py` | SASS opcode histogram, load waves, and loop analysis from `cuobjdump -sass` listings | `python3 tools/sass_kernel.py LISTING --symbol SYM [--print-loops]` |

---

## Benchmarking & Profiling

| Tool | Purpose | Usage |
|---|---|---|
| `tools/bench.py` | VRAM/clock-guarded harness builds, alternating A/B pairs, and `nsys` traces | `python3 tools/bench.py {build\|ab\|trace\|compare\|guard} ...` |
| `tools/bench_multiclient.py` | Concurrent HTTP/SSE load benchmark (`B=1,2,4,8`) + abrupt-disconnect slot cleanup test | `python3 tools/bench_multiclient.py [--url http://127.0.0.1:8081]` |
| `tools/nsys_ops.py` | Per-operation GPU time table from an `nsys` SQLite export | `python3 tools/nsys_ops.py trace.sqlite kernels.txt [--last 32]` |
| `tools/trace_medians.py` | Decile/median/mean kernel durations matching a regex from an `nsys` SQLite trace | `python3 tools/trace_medians.py trace.sqlite kernels.txt REGEX` |
| `tools/budget.py` | Kernel time vs HBM bytes read against the 936 GB/s bandwidth floor | `python3 tools/budget.py OPS_TABLE [--context 1100] [--bandwidth 936]` |
| `tools/clock_table.py` | Stage-level timing table from `-Dclock=true` SM cycle counter logs | `python3 tools/clock_table.py run.log MHZ [--trace ops.txt]` |
| `tools/spec_accept.py` | Speculative draft acceptance measurement (`tools/spec_accept/` prompts) | `python3 tools/spec_accept.py [--depths 1,2,3,5,7]` |

---

## Models, Audio, VRAM & Project Utilities

| Tool | Purpose | Usage |
|---|---|---|
| `tools/gguf_list.py` | Dump GGUF header metadata and tensor inventory (shapes, types, byte offsets) | `python3 tools/gguf_list.py FILE [--meta] [REGEX]` |
| `tools/gen_profile.zig` | Generate or verify a GGUF quantization profile (`.zon`) | `zig build profile -- <file.gguf> [out.zon]` · `-- --check <profile.zon> <file.gguf>` |
| `tools/neutrino-vram` | Shrink `neutrino-serve` Elastic VRAM before running an external GPU command, restore after | `tools/neutrino-vram [--url http://127.0.0.1:8081] 8G <cmd...>` |
| `tools/make_vxp.py` | Build compact VoXtream3 `.vxp` (`VXP1`) voice prompt files on CPU | `python3 tools/make_vxp.py ...` |
| `tools/ticket.py` | Zero-dep `.tickets/` tracker backed by `TODO#<id>` code anchors | `python3 tools/ticket.py {list\|show\|new\|note\|close\|refs\|check}` |
| `tools/refdump/` | Reference C++ tensor/vision dumper (`llama.cpp`) for parity harnesses | See [tools/refdump/README.md](../../tools/refdump/README.md) |
| `tools/sim/` | Offline trace simulators (`qsa_sim.py`, `sealkv_sim.py`, `kv_prefetch_sim.py`, `moe_cache_sim.py`) | `python3 tools/sim/<script>.py ...` |
