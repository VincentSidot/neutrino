# `neutrino` — AI Agent Onboarding

> Operational and development reference for AI agents working with `neutrino`.
> Human docs: [docs/onboarding/README.md](onboarding/README.md).
> Full engineering rules & benchmarks: [AGENTS.md](../AGENTS.md), [docs/STATE.md](STATE.md).

---

## 1. Environment & Constraints

- **Stack:** Pure-Zig (`0.17.1`, `build.zig.zon`) LLM & multimodal GPU inference engine compiling hand-fused NVPTX kernels (`Zig -> PTX -> SASS`, no CUDA C++, no `nvcc`, direct `libcuda`).
- **Target GPU:** NVIDIA Ampere `sm_86` (24 GiB RTX 3090, 936 GB/s HBM, PCIe Gen3 x16 ~12.7 GB/s). Keep peak VRAM `<= 22 GiB` (check `nvidia-smi` before GPU runs).
- **Zig version:** `zig version` must be `0.17.1` (`0.16.x` fails on NVPTX kernels with `LLVM ERROR: NVPTX aliasee must be a non-kernel function definition`).
- **Companion harness:** `tau` (separate repository; see `docs/ai-onboarding.md` in the `tau` repo).

---

## 2. Track A — Build & Operate `neutrino-serve`

### Profiles & build
List profiles: `zig build profiles` (`profiles/*.zon`). Any `-D` flag overrides profile defaults.

| Profile | Spec |
|---|---|
| `solo-32k` | `max_slots=1, max_rows=4, prefill_rows=1024, act_bits=8, kv_q4_1, mtp_head_q4k, mtp_draft_vocab=65536, max_ctx=32768` |
| `solo-1m` | `solo-32k` + `max_ctx=1048576, kv_host, kv_hot_blocks=2048` |
| `full-1m` | `max_slots=4, max_rows=6, max_ctx=1048576, kv_q4_1, kv_host, kv_hot_blocks=512, elastic_vram, mtp_head_q4k` |
| `voice-1m` | `full-1m` + `enable_stt=true, enable_tts=true` |
| `low-vram-elastic` | `max_slots=4, max_rows=4, prefill_rows=256, max_ctx=65536, kv_q4_1, kv_host, kv_hot_blocks=1024, elastic_vram` |

```sh
zig build build-serve -Dprofile=voice-1m -Dstrip=true      # ReleaseSafe -> zig-out/bin/neutrino-serve
zig build build-serve -Dprofile=solo-32k -Dfast-host=true  # Debug host (~8 s), ReleaseFast kernels
```

### Config & runtime
Precedence: `defaults < --config <file.zon|file.json> < CLI flags` (template: [configs/serve.example.zon](../configs/serve.example.zon); `~/` expands via `$HOME`; unknown fields error).

```sh
./zig-out/bin/neutrino-serve --config serve.zon --port 8081
NEUTRINO_LOG=info,http=debug ./zig-out/bin/neutrino-serve --config serve.zon
# NemoChonk-Nano-95B-A7B (Mistral Large 5 safetensors, skips Qwen4 GGUF):
./zig-out/bin/neutrino-serve --nemochonk-dir <snapshot_dir> --port 8081 \
  --nemochonk-ctx 32768 --nemochonk-mtp 2 --nemochonk-cold-policy balanced --nemochonk-kv-mode auto
# Unified AI Daemon (`127.0.0.1:13703`, boots unloaded at 0 MiB LLM VRAM, hot-swaps models.d/*.zon):
./zig-out/bin/neutrino-serve --daemon ~/.config/neutrino/daemon.zon --list-models
./zig-out/bin/neutrino-serve --daemon ~/.config/neutrino/daemon.zon
# systemd --user reference unit: configs/systemd/neutrino.service
```

### HTTP surface
- **Inference:** `POST /v1/chat/completions` (SSE, tool calling, `allowed_tools`, `tool_mode`, `thinking_budget_tokens`, `include_entropy`, opt-in LaTER `latent_steps`, `image_url`, `cache_namespace`, `cache_policy`), `POST /v1/completions`, `POST /v1/judge`, `POST /v1/vision/score` (1-pass `VQAScore`)
- **Sessions / KV:** `POST /v1/sessions`, `POST /v1/sessions/:id/fork`, `POST /v1/sessions/merge`, `POST /v1/cache/pin`, `DELETE /v1/cache/namespace/:ns`
- **Audio (`0 MiB` at rest):** `POST /v1/audio/transcriptions` (`?mood=true`), `POST /v1/audio/speech`, `POST /v1/audio/speech/stream`, `POST /v1/audio/decide`
- **Images (`0 MiB` at rest):** `POST /v1/images/generations`, `POST /v1/images/edits` (`model`, `denoise`, `seeds`/`n`, `taylorseer`, `dicache`)
- **RAG & Guard (`0 MiB` at rest):** `POST /v1/embeddings`, `POST /v1/rerank`, `POST /v1/guard/scan`
- **Control & Router (`alfred`/rofi/waybar compatible, zero autoload on `GET`):** `GET /health`, `GET /v1/models` (`/models`), `POST /v1/models/{load,unload}` (`/models/{load,unload}`), `GET /slots` (`/v1/slots`), `GET /metrics` (HTML for browsers, Prometheus `llamacpp:*` + `neutrino_*` for scrapers/CLI), `GET /v1/metrics` (JSON), `GET /v1/capabilities`, `GET /v1/vram/status`, `POST /v1/vram/{budget,policy,workflows}`, `POST /v1/cancel`, `GET /`

---

## 3. Track B — Develop & Contribute

Read [AGENTS.md](../AGENTS.md) and [docs/STATE.md](STATE.md) before modifying code.

### Module map
- `src/quant/`, `src/model/`, `src/runtime/`, `src/mathx/`, `src/blocks/`, `src/models/` — shared host+GPU (`comptime` model-as-data).
- `src/kernels/` — NVPTX primitives (`prim.zig`) & launchers.
- `src/cuda/`, `src/weights/` (`safetensors_loader.zig`), `src/tokenizer/`, `src/engine/` (`hybrid_moe_cache.zig`), `src/bench/`, `src/validate/` — host CUDA Driver API, GGUF/Safetensors/PLE, BPE + Tekken v15, generic MoE cache, execution & validation.
- `src/serve/` — unified HTTP/SSE server over `LlmBackend` (`llm_backend.zig`), `ContinuousScheduler(Spec)`, `NemoChonkBackend` (auto-detecting `PixtralEncoder`), `VramArbiter`, `ElasticExpertPool`, Radix + L3 disk KV.
- `src/nemochonk/` — Mistral Large 5 / NemoChonk-Nano-95B-A7B hybrid GPU/CPU `MXFP4` engine (`kernels.zig` on `src/blocks/ops/`, `expert_cache.zig`, `loader.zig`, `prefill.zig`, `dsa_indexer.zig`, `mtp.zig`, `serve_adapter.zig`).
- `src/vision/` (Qwen4 `encoder.zig` + NemoChonk `pixtral.zig`), `src/audio/` (`stt/`, `tts/`, `jev/`), `src/image_gen/` — pure-Zig NVPTX auxiliary engines (`0 MiB` VRAM at rest).

### Hard rules
1. Hooks: `git config core.hooksPath .githooks`.
2. Tickets: `python3 tools/ticket.py {list,show,new,note,close}`; closing a feature/perf ticket requires updating `docs/STATE.md` (`python3 tools/doc_drift.py --strict`).
3. Lint: `zig build lint` (`zlinter`) — **0 errors, 0 warnings** (`no_hidden_allocations`, `require_errdefer_dealloc`, `no_panic`, `no_debug_print`, `no_host_global_vars`).
4. Allocators & logging: explicit allocators, per-request `ArenaAllocator` (`.reset(.retain_capacity)`), stack `FixedBufferAllocator` for bounded formatting, **0 steady-state heap allocs** in decode/audio/frame loops, `std.log.scoped(.<subsystem>)`, host files `<= 1,500 L`.
5. Kernels: watch `@min(x, comptime_bound)` narrowing (cast explicitly), **0 spills / 0 stack** (`tools/sass_budget.py`), **0 PTX diff** on untouched kernels (`tools/ptx_same.py`).
6. Correctness & perf: re-run `tools/check.py` after numerical/kernel edits; benchmark only via alternating pairs (`tools/bench.py ab`) with SM clock & temp recorded.

### Verification commands
```sh
zig build fmt && zig build lint && zig build test
zig build qa                                 # lint, tests, py_lint, doc_drift, file budgets, profile matrix
zig build qa-full                            # + SASS 0-spill budget + GPU compute-sanitizer
python3 tools/check.py --model qwen4         # GPU numerical fingerprints
zig build test-nemochonk -Doptimize=ReleaseFast  # NemoChonk parity + MTP + ColdPolicy A/B
zig build test-nemochonk-prefill -Doptimize=ReleaseFast  # NemoChonk IMMA prefill
zig build test-nemochonk-dsa -Doptimize=ReleaseFast      # NemoChonk DSA 1M + SealKV
zig build test-nemochonk-vision -Doptimize=ReleaseFast   # NemoChonk Pixtral Vision parity + E2E
python3 tools/doc_drift.py --strict          # docs <-> code alignment
```
