# 04 — Usage & Testing

This guide covers running `neutrino-serve`, calling its HTTP/SSE APIs, managing VRAM at runtime, and testing your build.

---

## 1. Launching `neutrino-serve`

Configuration follows strict precedence:
```text
built-in defaults  <  --config <file.zon|file.json>  <  explicit CLI flags
```

Start from a config file and override any flag on the command line:

```sh
./zig-out/bin/neutrino-serve --config configs/serve.local.zon --port 8081
```

Or build and run in one command:

```sh
zig build serve -Dprofile=solo-32k -- --config configs/serve.local.zon
```

Print all CLI flags:

```sh
./zig-out/bin/neutrino-serve --help
```

### Runtime Logging
Control structured logs via `NEUTRINO_LOG` or `--log-level` (no rebuild needed):
```sh
NEUTRINO_LOG=info ./zig-out/bin/neutrino-serve --config configs/serve.local.zon
NEUTRINO_LOG=info,http=debug ./zig-out/bin/neutrino-serve --config configs/serve.local.zon
```

---

## 2. Core HTTP Endpoints

### Health, Models & Built-in Dashboards
```sh
curl -s http://127.0.0.1:8081/health | jq .
curl -s http://127.0.0.1:8081/v1/models | jq .
```
- **Embedded Web UI:** open `http://127.0.0.1:8081/` in a browser.
- **Live Metrics Dashboard:** open `http://127.0.0.1:8081/metrics` (JSON on `/v1/metrics`).

### Chat Completions (Streaming SSE + Tool Restrictions)
```sh
curl -N http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "stream": true,
    "messages": [{"role": "user", "content": "Explain SealKV in two sentences."}],
    "max_tokens": 128
  }'
```

Key `neutrino` extensions on `/v1/chat/completions`:
- `allowed_tools` & `tool_mode` — restrict callable tools via sampler mask without invalidating the KV prefix cache.
- `cache_namespace` & `cache_policy` (`"pin"`) — isolate and pin Radix/L3 disk KV prefixes.
- Multimodal `image_url` (data URI PNG/JPEG) — automatically triggers the ephemeral INT8 Vision encoder when `.mmproj` is configured.

### Free Fork / Merge Sessions
Create a persistent branchable session, fork it in `< 1 ms` (CoW), or merge branches:
- `POST /v1/sessions`
- `POST /v1/sessions/:id/fork`
- `POST /v1/sessions/merge`
- `POST /v1/cache/pin` / `DELETE /v1/cache/namespace/:ns`

### Audio Endpoints (`0 MiB` VRAM at rest)
Requires `-Denable-stt=true` / `-Denable-tts=true` (included in `voice-1m`) and model paths in your config:

- **Speech-to-Text (`POST /v1/audio/transcriptions`):**
  ```sh
  curl -s -F file=@sample.wav "http://127.0.0.1:8081/v1/audio/transcriptions?mood=true" | jq .
  ```
- **Text-to-Speech (`POST /v1/audio/speech`):**
  ```sh
  curl -s http://127.0.0.1:8081/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"input": "Hello from neutrino.", "voice": "amy", "style": "warm", "speed": 1.0}' \
    --output out.wav
  ```
- **Full-Duplex Streaming TTS:** `POST /v1/audio/speech/stream` (word-in / PCM-out, used by `tau voice`).
- **Audio Decision (`POST /v1/audio/decide`):** Jev-Tiny End-of-Utterance, barge-in, and mood detection.

### Image Generation & Editing (`0 MiB` VRAM at rest)
Requires `.image_dit`, `.image_te`, `.image_vae`, and `.image_tokenizer` in config:
- `POST /v1/images/generations` (supports opt-in `taylorseer` / `dicache` acceleration)
- `POST /v1/images/edits`

### Live VRAM Arbitration (`Elastic VRAM` + `VramArbiter`)
Inspect live residency and adjust VRAM budgets without restarting the server:

```sh
# Inspect VRAM status across LLM + auxiliary engines
curl -s http://127.0.0.1:8081/v1/vram/status | jq .

# Temporarily shrink MoE VRAM budget to 10 GiB (e.g. to launch Blender)
curl -s -X POST http://127.0.0.1:8081/v1/vram/budget \
  -H "Content-Type: application/json" \
  -d '{"vram_budget_mib": 10240}' | jq .
```

Also available: `POST /v1/vram/policy` and `POST /v1/vram/workflows`.

---

## 3. Testing & Verification

### Level 1 — CPU Unit Tests & Kernel Assembly (No GPU Required)
Runs all host/shared unit tests, fuzz corpus, OOM failure injection, zero-alloc guards, and assembles NVPTX kernels via `ptxas`:
```sh
zig build test
```
Run a single module's tests:
```sh
zig build test-serve
zig build test-tokenizer
zig build test-weights
```

### Level 2 — Fast QA Suite (Lint + Tests + Profile Matrix)
```sh
zig build qa
```

### Level 3 — GPU Smoke & Numerical Fingerprint Suite
Check `nvidia-smi` first to ensure VRAM headroom (`<= 22 GiB` peak).

Low-level CUDA & grid-barrier smoke tests:
```sh
zig build test-gpu
zig build test-barrier
```

Full Qwen4 numerical correctness suite against recorded fingerprints (`tests/fingerprints.json`):
```sh
python3 tools/check.py --model qwen4
```

Full cross-model suite (Inkling + Qwen4, plus long-context, prefill, and scheduler with `--full`):
```sh
python3 tools/check.py
python3 tools/check.py --full
```

### Level 4 — Targeted GPU Subsystem Harnesses
Pass `-Dmodel=<gguf> -Dref=<ref_dir>` when overriding default paths:
- **LLM:** `test-qwen4-tokenizer`, `test-qwen4-layer`, `test-qwen4`, `test-qwen4-mtp`, `test-qwen4-prefill`, `test-qwen4-kv2tier`, `test-qwen4-prefix-cache`, `test-qwen4-multiclient`, `test-qwen4-scheduler`, `test-qwen4-elastic`
- **Multimodal:** `test-qwen4-vision`, `test-qwen4-stt` (`-Denable-stt=true`), `test-qwen4-tts` (`-Denable-tts=true`), `test-jev`
- **Image Gen:** `test-image-gen-lot1`, `test-image-gen-vae`, `test-image-gen-dit`, `test-image-gen-e2e`, `test-ideogram46`

---

## 4. Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `LLVM ERROR: NVPTX aliasee must be a non-kernel function definition` | Wrong Zig version (likely `0.16.0`). Run `zig version` from the repo root; `.zvm` requires `0.17.1`. |
| `OutOfMemory` / CUDA OOM at startup | Another process (e.g. `llamacpp@router.service`) is holding VRAM. Check `nvidia-smi`, unload external models, or switch to `-Dprofile=low-vram-elastic` / lower `.vram_ceiling`. |
| `InvalidConfig` on `--config` | Unknown field name or syntax error in `.zon`/`.json`. Compare against `configs/serve.example.zon`. |
| `/v1/audio/transcriptions` or `/v1/audio/speech` returns unavailable | Binary was built without `-Denable-stt=true` / `-Denable-tts=true` (use `-Dprofile=voice-1m`), or model paths are unset in config. |
| Slow build when editing only HTTP/server code | Pass `-Dfast-host=true` (`~8 s` host rebuild while keeping GPU kernels `.ReleaseFast`). |

---

**Want to contribute or modify the engine?** Continue to [05 — Development Onboarding](05-development.md).
**Want to connect an agent CLI / voice TUI to `neutrino-serve`?** See [../tau/docs/onboarding/README.md](../../../tau/docs/onboarding/README.md).
