# `neutrino` — Human Onboarding Guide

Welcome to **`neutrino`**, a pure-Zig (`0.17.1`) LLM and multimodal GPU inference engine built around hand-fused NVPTX kernels (`Zig -> PTX -> SASS`, no CUDA C++, no `nvcc`) for a single **NVIDIA RTX 3090** (`sm_86`, 24 GiB).

This documentation is split into two independent tracks so you only read what you need:

## Track 1 — Setup, Custom Builds & Usage (Operators / Users)

Follow these four guides in order to go from a fresh checkout to a running, tested server compiled for your exact workload:

1. **[01 — Setup From Scratch](01-setup-from-scratch.md)**
   Install prerequisites (Zig `0.17.1` via `zvm`, NVIDIA driver, `ptxas`), check VRAM safety, obtain model weights, write a `.zon` config, and run your first build.
2. **[02 — Core Concepts](02-concepts.md)**
   Understand how `neutrino` works under the hood: pure-Zig NVPTX, `comptime` model-as-data, Qwen4's hybrid architecture, SealKV & 2-tier/3-tier KV caching, Elastic MoE VRAM, and `VramArbiter` (`0 MiB` at rest for multimodal engines).
3. **[03 — Custom Builds (Compile Exactly What You Want)](03-custom-builds.md)**
   Master `profiles/*.zon` and every `-D` compile-time option so you can build the exact binary you need (max-speed solo 32k, 1M context, full voice, GPU-sharing elastic VRAM, Inkling 2 Mini, or `<10 s` fast-host builds).
4. **[04 — Usage & Testing](04-usage-and-testing.md)**
   Run `neutrino-serve`, call every HTTP/SSE endpoint (Chat, Vision, STT, Streaming TTS, Jev Decide, Image Gen/Edit, Sessions, VRAM control), use the embedded Web UI, and verify your installation with CPU & GPU tests.

## Track 2 — Development & Contributing (Engineers)

Ready to modify host code, write NVPTX kernels, or benchmark optimizations? Start here:

5. **[05 — Development Onboarding](05-development.md)**
   Module architecture, coding & allocator discipline, kernel/SASS rules, git hooks, ticket workflow, QA suites, and performance benchmarking methodology.

---

## Other Entry Points

- **AI Agents:** See [docs/ai-onboarding.md](../ai-onboarding.md) and [AGENTS.md](../../AGENTS.md).
- **Current Benchmarks & Status:** See [docs/STATE.md](../STATE.md).
- **Companion Agent Harness (`tau`):** See [../tau/docs/onboarding/README.md](../../../tau/docs/onboarding/README.md) to pair `neutrino-serve` with `tau` (CLI, `tau chat`, and full-duplex `tau voice`).
