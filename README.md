# neutrino

> **Let's blow your RTX 3090** — hand-fused pure-Zig NVPTX LLM & multimodal inference, zero CUDA C++.

A pure-Zig (`0.17.1`) LLM and multimodal GPU inference engine built around **hand-fused NVPTX kernels** (`Zig -> PTX -> SASS`, no CUDA C++, no `nvcc`), engineered for a single **RTX 3090** (`sm_86`, 24 GiB, 936 GB/s HBM, PCIe Gen3 x16).

Models are described at `comptime` as data (`ServeSpec` + reusable block ops). Everything auxiliary (Vision, STT, TTS, Audio Decision, Image Gen/Edit) holds **`0 MiB` VRAM at rest** and arbitrates headroom dynamically with Elastic MoE via `VramArbiter`.

## What runs on one RTX 3090

| Subsystem | Model | Measured Speed (RTX 3090) | VRAM (Rest -> Warm) |
|---|---|---|---|
| **LLM** (`src/nemochonk/`) | **NemoChonk-Nano-95B-A7B** (Mistral 5, native `MXFP4`, `1M` ctx + Pixtral Vision) | **`83.6 tok/s`** raw · **`112–123.6 tok/s`** MTP-2/Adaptive (prose) · **`110.9 tok/s`** code · **`1,404 tok/s`** IMMA prefill · **`61.1 tok/s`** @ `1M` SealKV (`1.04 s` warm load, `399 ms` Pixtral Vision) | `19.95–21.89 GiB` (W-TinyLFU hot slabs + `mmap` cold + `1M` SealKV + `0 MiB` Vision at rest) |
| **LLM** (`src/blocks/qwen4/`) | **Qwen4-35B-A3B** (`UD-IQ4_XS`, 1M ctx) | **`185.6 tok/s`** decode · **`241–343 tok/s`** native MTP · **`4,591 tok/s`** prefill · **`415 tok/s`** `B=8` | `12.9–22.0 GiB` (Elastic MoE + 2-tier KV) |
| **LLM** (`src/blocks/inkling/`) | **Inkling 2 Mini** (`NVFP4`) | **`98 tok/s`** (`1.65×` llama.cpp) | `<= 22 GiB` |
| **Vision** (`src/vision/`) | `Qwen4 mmproj` (INT8 `RHT128`) | **`82.5 ms`** (`640×488`) / **`177.7 ms`** (`1280×720`, `6.14×` vs BF16) | `0 -> 454 MiB` |
| **STT** (`src/audio/stt/`) | Cohere Transcribe 2.0 Nano (`Q4_K`) | **`172 ms`** on 11 s audio (`64× RT`, `3.95 %` FR WER) | `0 -> ~0.85 GiB` |
| **Streaming TTS** (`src/audio/tts/`) | VoXtream3 + Mimi (CUDA Graphs) | **`18.8–32.7 ms`** TTFA (`11–22× RT`), `< 5 ms` barge-in, 6-slot style LRU | `0 -> ~0.72–0.94 GiB` |
| **Audio Decide** (`src/audio/jev/`) | `Qwen-Audio-3.1-Jev-Tiny` (`Q8_0`) | **`9.7 ms`** E2E (`73×` vs ONNX CPU — EOU, barge-in, mood) | `0 -> 800 MiB` |
| **Image Gen / Edit** (`src/image_gen/`) | **Qwen-Image-2.1** & **Ideogram 4.6** (`int8_convrot`) | **`3.22 s`** warm (`1.81 s` TaylorSeer) / **`8.02 s`** TE-hit (`5.28 s` TaylorSeer) | **`0 MiB`** (ephemeral stage-by-stage) |

Full benchmark conditions and precision policy live in [docs/STATE.md](docs/STATE.md). See [docs/models/README.md](docs/models/README.md) for the full supported models and upstream licenses matrix.

## Build

**Prerequisites:** Linux x86_64, NVIDIA driver (`libcuda`), **Zig `0.17.1`** (pinned in `.zvm` — always run `zig` from the repo root), and `ptxas` (CUDA toolkit; optional with `-Dcubin=false`).

```sh
zig build profiles                                          # list build profiles in profiles/
zig build build-serve -Dprofile=voice-1m                    # full LLM + Vision + STT + TTS + Jev + Image Gen
zig build build-serve -Dprofile=solo-32k                    # lean single-client Qwen4 server
zig build build-serve -Dprofile=solo-32k -Dfast-host=true   # ~8 s host iteration (GPU kernels stay ReleaseFast)
```

Binary output: `zig-out/bin/neutrino-serve`.

## Usage

Start from a `.zon` or `.json` config file (template in [configs/serve.example.zon](configs/serve.example.zon)); CLI flags override config values:

```sh
./zig-out/bin/neutrino-serve --config configs/serve.example.zon --port 8081

# Or serve Mistral 5 / NemoChonk-Nano-95B-A7B directly from safetensors (`silent` / `balanced` / `max` CPU budget, up to 1M SealKV):
./zig-out/bin/neutrino-serve --nemochonk-dir ~/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/<rev> \
  --port 8081 --nemochonk-ctx 32768 --nemochonk-mtp 2 --nemochonk-cold-policy balanced --vram-ceiling 22000
```

Key HTTP endpoints (OpenAI-compatible + native extensions):
- `POST /v1/chat/completions` — streaming SSE, tool calling, dynamic `allowed_tools` / `tool_mode`, `thinking_budget_tokens` + `include_entropy`, training-free LaTER `latent_steps`, multimodal images, Free Fork/Merge (`/v1/sessions`).
- `POST /v1/vision/score` — native 1-pass `VQAScore` on resident Qwen4 (`0 MiB` extra VRAM).
- `POST /v1/audio/transcriptions` (`?mood=true`), `POST /v1/audio/speech` (`style`, `speed`/`speaking_rate`), `POST /v1/audio/speech/stream` (full-duplex word-in / PCM-out), `POST /v1/audio/decide` (EOU / barge-in / mood).
- `POST /v1/images/generations`, `POST /v1/images/edits` (`model`, `denoise`, `seeds`/`n`, opt-in `taylorseer` / `dicache` acceleration).
- `GET /v1/capabilities`, `GET /v1/vram/status`, `POST /v1/vram/{budget,policy,workflows}`, `GET /metrics`, `GET /` (embedded Web UI).

## Developing & Constraints

### Repository layout
- `src/blocks/` — `comptime` model ops (`qwen4/`, `inkling/`, shared `ops/`).
- `src/nemochonk/` — Mistral Large 5 / NemoChonk-Nano-95B-A7B hybrid GPU/CPU `MXFP4` engine (W-TinyLFU + async PCIe swap, `IMMA.16832` prefill, DSA `1M` + `SealKV`, native MTP-3, `ServeAdapter`).
- `src/kernels/` — shared NVPTX primitives (`prim.zig`) and launchers.
- `src/serve/` — HTTP/SSE server, `ContinuousScheduler(Spec)`, `VramArbiter`, `ElasticExpertPool`, Radix KV cache.
- `src/vision/`, `src/audio/`, `src/image_gen/` — self-contained pure-Zig NVPTX auxiliary engines (`0 MiB` at rest).
- `tests/` — GPU parity & stress harnesses; `tools/` — `bench.py`, `check.py`, `qa.py`, `ticket.py`, `ptx_same.py`, `sass_budget.py`.

### Non-negotiable engineering rules
- **Machine safety (`<= 22 GiB` peak VRAM):** the GPU drives the desktop. Size worst-case buffers up front, check `nvidia-smi` before GPU runs, and keep auxiliary engines at `0 MiB` at rest.
- **Correct before fast:** every kernel has a CPU/reference parity check; every optimization re-runs `tools/check.py` and compares paired `tools/bench.py ab` runs at recorded SM clock & temperature.
- **Zero warnings, zero spills:** `zig build lint` (`zlinter`) must pass with **0 errors & 0 warnings** (`no_hidden_allocations`, `require_errdefer_dealloc`, `no_panic`, `no_debug_print`, `no_host_global_vars`). Hot kernels must assemble with **0 register spills / 0 stack** (`tools/sass_budget.py`), and untouched LLM kernels must keep 0 PTX diff (`tools/ptx_same.py`).
- **Allocator discipline:** per-request `ArenaAllocator`, stack `FixedBufferAllocator` for bounded formatting, **zero steady-state heap allocations** in decode/audio/frame loops, and `std.log.scoped(.<subsystem>)` for logging.
- **Host file budget:** keep host files `<= 1,500` lines (enforced by `tools/qa.py`).

### QA, Git hooks & Tickets
Enable repository hooks once:

```sh
git config core.hooksPath .githooks
```

- `pre-commit` runs `zig build lint` (0 warnings), `tools/ticket.py check`, `zig build test` (unit + fuzz + OOM + 0-alloc guards), and `tools/py_lint.py`.
- `pre-push` runs `python3 tools/qa.py --fast --no-matrix`; run `zig build qa` for the profile compile matrix and `zig build qa-full` for SASS spill + GPU `compute-sanitizer` checks.
- **Tickets & source of truth:** work is tracked in `.tickets/` via `python3 tools/ticket.py {list,show,new,note,close}`. Closing a feature or perf ticket includes updating [docs/STATE.md](docs/STATE.md) (`python3 tools/doc_drift.py --strict` flags drift).

See [AGENTS.md](AGENTS.md) for the full command reference and kernel guidelines.

## Onboarding

- **Humans (Setup, Concepts, Custom Builds, Usage & Development):** [docs/onboarding/README.md](docs/onboarding/README.md)
- **AI Agents (Quick Bootstrap):** [docs/ai-onboarding.md](docs/ai-onboarding.md)
