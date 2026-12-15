# 04 — Usage & Verification

## 1. Runtime Configuration & Logging

Precedence: `built-in defaults < --config <file.zon|file.json> < explicit CLI flags`.

```sh
./zig-out/bin/neutrino-serve --config serve.zon --port 8081
# Build + launch directly:
zig build serve -Dprofile=solo-32k -- --config serve.zon
# Full CLI flag reference:
./zig-out/bin/neutrino-serve --help
```

Structured logging is filtered at runtime via `NEUTRINO_LOG` or `--log-level` (e.g. `info`, `debug`, `info,http=debug`).

---

## 2. HTTP / SSE API Surface

### Health, Models & Telemetry
- `GET /health`, `GET /v1/models`
- `GET /` (embedded Web UI), `GET /metrics` (HTML dashboard), `GET /v1/metrics` (JSON)

### Chat & Completions
- `POST /v1/chat/completions`, `POST /v1/completions` (JSON or `stream: true` SSE).
- Native extensions:
  - `allowed_tools` / `tool_mode` — sampler-level tool masking with zero KV cache invalidation.
  - `cache_namespace` / `cache_policy: "pin"` — Radix / L3 disk KV isolation & pinning.
  - `image_url` (base64 PNG/JPEG data URI) — invokes ephemeral INT8 Vision encoder when `.mmproj` is configured.

### Sessions & Cache Control
- `POST /v1/sessions` — create persistent branchable session.
- `POST /v1/sessions/:id/fork` — `< 1 ms` CoW fork.
- `POST /v1/sessions/merge` — longest-branch CoW + exact delta replay.
- `POST /v1/cache/pin` / `DELETE /v1/cache/namespace/:ns`

### Audio (`0 MiB` VRAM at rest)
Requires `-Denable-stt=true` / `-Denable-tts=true` (included in `voice-1m`) and configured weights:
- `POST /v1/audio/transcriptions` (`?mood=true` enables Jev-Tiny mood tagging)
- `POST /v1/audio/speech` (`voice`, `style`, `speed`/`speaking_rate`)
- `POST /v1/audio/speech/stream` (full-duplex word-in / PCM-out streaming)
- `POST /v1/audio/decide` (Jev-Tiny EOU, barge-in, mood)

### Image Generation & Editing (`0 MiB` VRAM at rest)
Requires `.image_dit`, `.image_te`, `.image_vae`, `.image_tokenizer`:
- `POST /v1/images/generations` (opt-in `taylorseer` / `dicache` acceleration)
- `POST /v1/images/edits`

### Live VRAM Arbitration
```sh
curl -s http://127.0.0.1:8081/v1/vram/status | jq .
curl -s -X POST http://127.0.0.1:8081/v1/vram/budget \
  -H "Content-Type: application/json" -d '{"vram_budget_mib": 10240}' | jq .
```
Also: `POST /v1/vram/policy`, `POST /v1/vram/workflows`.

---

## 3. Verification & Test Suites

### CPU unit tests & kernel assembly (no GPU required)
```sh
zig build test                          # all modules (unit + fuzz + OOM + 0-alloc) + ptxas assembly
zig build test-serve                    # single module (test-tokenizer, test-weights, test-audio, ...)
zig build qa                            # lint (0 warnings), tests, py_lint, doc_drift, file budgets, profile matrix
```

### GPU smoke & numerical fingerprints
Confirm `<= 22 GiB` peak VRAM headroom (`nvidia-smi`) before GPU runs:
```sh
zig build test-gpu                      # CUDA smoke + level tests
zig build test-barrier                  # grid-barrier stress test
python3 tools/check.py --model qwen4    # Qwen4 numerical fingerprints (tests/fingerprints.json)
python3 tools/check.py --full           # Inkling + Qwen4 + long-context + prefill + scheduler
```

### Targeted GPU harnesses (override paths via `-Dmodel=<gguf> -Dref=<ref_dir>`)
- **LLM:** `test-qwen4-tokenizer`, `test-qwen4-layer`, `test-qwen4`, `test-qwen4-mtp`, `test-qwen4-prefill`, `test-qwen4-kv2tier`, `test-qwen4-prefix-cache`, `test-qwen4-multiclient`, `test-qwen4-scheduler`, `test-qwen4-elastic`
- **Multimodal:** `test-qwen4-vision`, `test-qwen4-stt` (`-Denable-stt=true`), `test-qwen4-tts` (`-Denable-tts=true`), `test-jev`
- **Image Gen:** `test-image-gen-lot1`, `test-image-gen-vae`, `test-image-gen-dit`, `test-image-gen-e2e`, `test-ideogram46`

---

## 4. Common Diagnostics

| Symptom | Cause & Fix |
|---|---|
| `LLVM ERROR: NVPTX aliasee must be a non-kernel function definition` | Wrong Zig version (likely `0.16.0`). Check `zig version`; `build.zig.zon` requires `0.17.1`. |
| CUDA OOM at startup | Insufficient free VRAM. Check `nvidia-smi`, free external GPU allocations, or use `-Dprofile=low-vram-elastic` / lower `.vram_ceiling`. |
| `InvalidConfig` on `--config` | Unknown field or syntax error in `.zon`/`.json`; diff against `configs/serve.example.zon`. |
| Audio endpoints unavailable | Binary built without `-Denable-stt=true` / `-Denable-tts=true` (use `voice-1m`), or model paths unset. |
| Slow host rebuilds | Pass `-Dfast-host=true` (`~8 s` host rebuild, GPU kernels stay `.ReleaseFast`). |

---

**Contributing?** See [05 — Development Guide](05-development.md).
**Agent harness (`tau`):** See [../tau/docs/onboarding/README.md](../../../tau/docs/onboarding/README.md).
