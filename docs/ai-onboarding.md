# `neutrino` — AI Agent Onboarding

> Machine-actionable bootstrap for AI agents operating or developing on `neutrino`.
> For human-paced tutorials, see [docs/onboarding/README.md](onboarding/README.md).
> For full engineering rules and benchmark history, read [AGENTS.md](../AGENTS.md) and [docs/STATE.md](STATE.md).

---

## 1. Project Identity & Hard Constraints

- **What:** Pure-Zig (`0.17.1`) LLM & multimodal GPU inference engine compiling hand-fused NVPTX kernels (`Zig -> PTX -> SASS`, no CUDA C++, no `nvcc`).
- **Target hardware:** Single **NVIDIA RTX 3090** (`sm_86`, 24 GiB VRAM, 936 GB/s HBM, PCIe Gen3 x16 ~12.7 GB/s, no FP4/FP8 tensor cores).
- **Desktop safety (CRITICAL):** The GPU drives the desktop compositor. **Never exceed `22 GiB` peak VRAM.**
  - Always run `nvidia-smi` before launching GPU harnesses or `neutrino-serve`.
  - If `llamacpp@router.service` (port `8080`) holds VRAM, unload its model via API — **never** stop/restart user systemd services:
    ```sh
    curl -X POST http://127.0.0.1:8080/models/unload -d '{"model":"<id>"}'
    ```
- **Zig version & `zvm` trap (CRITICAL):** `.zvm` pins Zig `0.17.1` **per working directory**. Always execute `zig` from the repo root (`/path/to/neutrino`) and verify `zig version` is `0.17.1`. Running `zig` from `/tmp` or a scratch folder may fall back to `0.16.0` and fail on NVPTX kernels (`LLVM ERROR: NVPTX aliasee must be a non-kernel function definition`).
- **Companion harness:** `../tau` is the pure-Zig agent daemon/CLI/voice frontend designed for `neutrino-serve` (see [../tau/docs/ai-onboarding.md](../../tau/docs/ai-onboarding.md)).

---

## 2. Track A — Setup & Operate `neutrino-serve`

### Verify environment
```sh
zig version                # must print 0.17.1
which ptxas                # CUDA toolkit assembler (optional if passing -Dcubin=false)
nvidia-smi                 # confirm RTX 3090 + free VRAM
```

### Choose a build profile & compile
List profiles with `zig build profiles`. Profiles live in `profiles/*.zon` and any explicit `-D` flag overrides them:

| Profile | Use Case | Key Flags |
|---|---|---|
| `solo-32k` | Max-speed single-client Qwen4 (32k VRAM KV) | `max_slots=1, max_rows=4, act_bits=8, kv_q4_1, mtp_head_q4k` |
| `solo-1m` | Single-client 1M context (2-tier host+VRAM KV) | `max_slots=1, max_ctx=1048576, kv_host, kv_hot_blocks=2048` |
| `full-1m` | Multi-client 1M ctx + Elastic MoE VRAM | `max_slots=4, max_rows=6, elastic_vram, kv_host, kv_hot_blocks=512` |
| `voice-1m` | `full-1m` + native STT (Cohere2) & TTS (VoXtream3+Mimi) | `full-1m` + `enable_stt=true, enable_tts=true` |
| `low-vram-elastic` | GPU sharing (e.g. Blender/games), 64k ctx | `max_slots=4, prefill_rows=256, elastic_vram, max_ctx=65536` |

Build commands:
```sh
zig build build-serve -Dprofile=voice-1m                   # production ReleaseSafe -> zig-out/bin/neutrino-serve
zig build build-serve -Dprofile=solo-32k -Dfast-host=true  # ~8 s host rebuild (kernels stay ReleaseFast)
zig build build-serve -Dprofile=full-1m -Dstrip=true       # stripped ReleaseSafe (~10 s faster link)
```

### Configure & run
Precedence: `built-in defaults < --config <file.zon|file.json> < explicit CLI flags`.
Template: [configs/serve.example.zon](../configs/serve.example.zon) (tilde `~/` expands via `$HOME`; unknown fields are rejected).

```sh
./zig-out/bin/neutrino-serve --config configs/serve.example.zon --port 8081
# Override log verbosity without editing config:
NEUTRINO_LOG=info,http=debug ./zig-out/bin/neutrino-serve --config my.zon
```

### Verify live server & endpoints
```sh
curl -s http://127.0.0.1:8081/health | jq .
curl -s http://127.0.0.1:8081/v1/models | jq .
curl -s http://127.0.0.1:8081/v1/vram/status | jq .
```

Key HTTP routes:
- **Chat / Completion:** `POST /v1/chat/completions` (SSE, tool calling, `allowed_tools`, `tool_mode`, multimodal `image_url`, `cache_namespace`, `cache_policy`), `POST /v1/completions`
- **Sessions & Cache:** `POST /v1/sessions`, `POST /v1/sessions/:id/fork`, `POST /v1/sessions/merge`, `POST /v1/cache/pin`, `DELETE /v1/cache/namespace/:ns`
- **Audio (`0 MiB` at rest):** `POST /v1/audio/transcriptions` (`?mood=true`), `POST /v1/audio/speech`, `POST /v1/audio/speech/stream`, `POST /v1/audio/decide`
- **Images (`0 MiB` at rest):** `POST /v1/images/generations`, `POST /v1/images/edits`
- **Control & Telemetry:** `GET /health`, `GET /v1/vram/status`, `POST /v1/vram/{budget,policy,workflows}`, `GET /metrics`, `GET /` (embedded Web UI)

---

## 3. Track B — Develop & Contribute

Read [AGENTS.md](../AGENTS.md) and [docs/STATE.md](STATE.md) before modifying code.

### Repository map
- `src/quant/`, `src/model/`, `src/runtime/`, `src/mathx/` — shared host+device core (model as `comptime` data).
- `src/blocks/` — `comptime` model blocks (`qwen4/`, `inkling/`, shared `ops/`).
- `src/kernels/` — shared NVPTX primitives (`prim.zig`) and launchers.
- `src/serve/` — HTTP/SSE server, `ContinuousScheduler(Spec)`, `VramArbiter`, `ElasticExpertPool`, Radix KV + L3 disk cache.
- `src/vision/`, `src/audio/` (`stt/`, `tts/`, `jev/`), `src/image_gen/` — self-contained pure-Zig NVPTX auxiliary engines (`0 MiB` VRAM at rest).
- `tests/` — GPU parity, fingerprint, and stress harnesses.
- `tools/` — `qa.py`, `check.py`, `bench.py`, `ticket.py`, `doc_drift.py`, `ptx_same.py`, `sass_budget.py`, `kernels.py`.

### Mandatory workflow & guardrails
1. **Enable git hooks once:** `git config core.hooksPath .githooks`
2. **Tickets:** Track work via `python3 tools/ticket.py {list,show,new,note,close}`. Closing a feature/perf ticket requires updating `docs/STATE.md` (`python3 tools/doc_drift.py --strict`).
3. **Zero warnings:** `zig build lint` (`zlinter`) must exit 0 with **0 errors & 0 warnings** (`no_hidden_allocations`, `require_errdefer_dealloc`, `no_panic`, `no_debug_print`, `no_host_global_vars`).
4. **Allocator & logging rules:**
   - Pass allocators explicitly; use `ArenaAllocator` (`.reset(.retain_capacity)`) per request, `FixedBufferAllocator` for bounded formatting, **zero steady-state heap allocations** in decode/audio/frame loops.
   - Use `std.log.scoped(.<subsystem>)`; never `std.debug.print` in engine/server code.
   - Keep host files `<= 1,500` lines.
5. **GPU kernel rules:**
   - Watch `@min(x, comptime_bound)` integer narrowing traps in kernels — cast explicitly (`@as(u32, @min(...))`).
   - Hot kernels must have **0 register spills / 0 stack** (`python3 tools/sass_budget.py`).
   - Untouched LLM kernels must have **0 PTX diff** (`python3 tools/ptx_same.py <commit>`).
6. **Correct before fast:** Re-run `python3 tools/check.py` after any numerical or kernel change. Benchmark only in alternating pairs via `python3 tools/bench.py ab BIN_A BIN_B` with SM clock and temperature recorded.

### Essential verification commands
```sh
zig build fmt                                # format in place
zig build lint                               # zlinter (0 errors, 0 warnings)
zig build test                               # CPU unit, fuzz, OOM, 0-alloc tests + kernel assembly
zig build test -Dtarget-model=inkling2_mini  # include Inkling kernels
zig build qa                                 # fast QA suite (lint, tests, py_lint, file budgets, profile matrix)
zig build qa-full                            # full QA (+ SASS 0-spill budget + GPU compute-sanitizer)
python3 tools/check.py --model qwen4         # GPU numerical fingerprint suite (Qwen4)
python3 tools/doc_drift.py --strict          # verify docs/STATE.md & AGENTS.md alignment
```
