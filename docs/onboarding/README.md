# `neutrino` — Documentation

Pure-Zig (`0.17.1`) LLM and multimodal GPU inference engine compiling hand-fused NVPTX kernels (`Zig -> PTX -> SASS`, no `nvcc`, direct `libcuda`) targeting `sm_86` (24 GiB).

## Setup, Custom Builds & Operations

1. **[01 — Setup & Quickstart](01-setup-from-scratch.md)** — toolchain (`Zig 0.17.1`, `libcuda`, `ptxas`), weight layout, `.zon`/`.json` config, first build and health check.
2. **[02 — Architecture & Concepts](02-concepts.md)** — pure-Zig NVPTX, `comptime` model-as-data, Qwen4 hybrid layers (GDN/QSA/MoE/PLE/MTP), SealKV & 3-tier KV, Elastic MoE, `VramArbiter` (`0 MiB` at rest).
3. **[03 — Custom Builds](03-custom-builds.md)** — `profiles/*.zon`, full `-D` compile-time matrix, and targeted build recipes.
4. **[04 — Usage & Verification](04-usage-and-testing.md)** — runtime config, HTTP/SSE API surface, VRAM control, CPU/GPU test harnesses, and diagnostics.

## Development & Contributing

5. **[05 — Development Guide](05-development.md)** — module boundaries, allocator/lint/SASS/PTX guardrails, git hooks, tickets, QA, and paired benchmarking.

---

- **AI Agents:** [docs/ai-onboarding.md](../ai-onboarding.md) · [AGENTS.md](../../AGENTS.md)
- **Tooling Reference:** [docs/tooling/README.md](../tooling/README.md)
- **Supported Models & Licenses:** [docs/models/README.md](../models/README.md)
- **Benchmarks & Precision Policy:** [docs/STATE.md](../STATE.md)
- **Companion Agent Harness:** `tau` (separate repository; see `docs/onboarding/README.md` in `tau`)
