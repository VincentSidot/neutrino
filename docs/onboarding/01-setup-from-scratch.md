# 01 — Setup From Scratch

This guide takes you from a clean Linux machine to a running `neutrino-serve` instance answering your first chat request.

---

## 1. Hardware & OS Prerequisites

| Requirement | Details |
|---|---|
| **OS** | Linux `x86_64` |
| **GPU** | NVIDIA RTX 3090 (`sm_86`, 24 GiB VRAM) — kernels are explicitly targeted to `sm_86` |
| **NVIDIA Driver** | Working `libcuda.so` (`nvidia-smi` succeeds) |
| **Zig** | **`0.17.1`** exact (required by `build.zig.zon`, pinned in `.zvm`) |
| **CUDA `ptxas`** | Recommended (e.g. CUDA toolkit `/opt/cuda/bin/ptxas`). Without it, pass `-Dcubin=false` to let the driver JIT-compile PTX on first load |
| **Python 3** | Needed only for helper scripts (`tools/check.py`, `tools/qa.py`, `tools/bench.py`) |

---

## 2. Install Zig `0.17.1` (and Avoid the `zvm` Trap)

`neutrino` pins Zig `0.17.1` in `.zvm`. If you use `zvm`:

```sh
zvm i 0.17.1
cd /path/to/neutrino
zig version
# Expected: 0.17.1
```

> **Important (`zvm` directory trap):** `zvm` reads `.zvm` from your **current working directory**. If you run `zig` from `/tmp` or a scratch directory outside the repo, `zvm` may silently select an older Zig (such as `0.16.0`), which fails to compile NVPTX kernels with `LLVM ERROR: NVPTX aliasee must be a non-kernel function definition`. Always run `zig` from the repository root and check `zig version` first if you see a strange compiler error.

---

## 3. Check GPU & VRAM Safety First

On a workstation where the RTX 3090 also drives your desktop compositor (e.g. Hyprland), **never exceed ~22 GiB total VRAM**.

Before building or launching GPU workloads:

```sh
nvidia-smi
```

Check how much VRAM is already in use. If a local `llamacpp@router.service` (port `8080`) is holding a model in VRAM, unload it cleanly via HTTP rather than stopping the service:

```sh
curl -X POST http://127.0.0.1:8080/models/unload -d '{"model":"<model-id>"}'
```

---

## 4. Prepare Model Weights

`neutrino` reads standard GGUF files for the main LLM, Vision, STT, and Jev, and Safetensors for TTS and Image Gen.

### Minimum required (text-only Qwen4-35B-A3B)
Place the Qwen4-35B-A3B GGUF shards (e.g. `UD-IQ4_XS` 2-shard split) in a local directory such as `~/.local/share/llamacpp-models/`:
- Shard 1: `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (main weights)
- Shard 2: `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (PLE tables — auto-discovered alongside shard 1, or set explicitly via `.ple_path`)

### Optional auxiliary weights (all `0 MiB` VRAM at rest)
- **Vision:** `Qwen4-35B-A3B-mmproj-BF16.gguf` (auto-enabled if present at the default path unless `--no-vision` is passed)
- **STT:** `cohere-transcribe-2-nano-q4_k.gguf` (requires `-Denable-stt=true`)
- **TTS:** VoXtream3 snapshot directory + Mimi `safetensors` checkpoint + optional voices directory (requires `-Denable-tts=true`)
- **Audio Decide (Jev-Tiny):** `qwen-audio-3.1-jev-tiny-q8_0.gguf`
- **Image Gen / Edit:** Qwen-Image-2.1 or Ideogram 4.6 `int8_convrot` DiT + text encoder + VAE + tokenizer

---

## 5. First Build & Sanity Check

First, run the CPU unit tests to confirm your toolchain and kernel assembly (`ptxas`) work:

```sh
zig build test
```

Next, compile `neutrino-serve`. For a fast first test with a single client and 32k context in VRAM:

```sh
zig build build-serve -Dprofile=solo-32k
```

This produces `zig-out/bin/neutrino-serve`. (See [03 — Custom Builds](03-custom-builds.md) for all profiles and flags, including `voice-1m`, `full-1m`, and `-Dfast-host=true`.)

---

## 6. Create Your Configuration File

Copy the example config and edit the paths to match your machine:

```sh
cp configs/serve.example.zon configs/serve.local.zon
```

A minimal `configs/serve.local.zon` for text + vision looks like:

```zig
.{
    .host = "127.0.0.1",
    .port = 8081,
    .model = "~/.local/share/llamacpp-models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    .ple = "mmap",
    .reasoning_effort = "high",
    .mtp = true,
    // Optional Vision (0 MiB VRAM at rest):
    // .mmproj = "~/.local/share/llamacpp-models/Qwen4-35B-A3B-mmproj-BF16.gguf",
}
```

> Both `.zon` and `.json` config files are supported. Leading `~/` expands using `$HOME`, and unknown fields are rejected immediately so typos never silently fall back to defaults.

---

## 7. Launch & Verify

Start the server:

```sh
./zig-out/bin/neutrino-serve --config configs/serve.local.zon
```

In a second terminal, check health and send a test completion:

```sh
curl -s http://127.0.0.1:8081/health | jq .

curl -s http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Reply with exactly: NEUTRINO_OK"}],
    "max_tokens": 32
  }' | jq -r '.choices[0].message.content'
```

You can also open `http://127.0.0.1:8081/` in a browser for the embedded zero-dependency Web UI, or `http://127.0.0.1:8081/metrics` for live telemetry.

---

**Next:** [02 — Core Concepts](02-concepts.md)
