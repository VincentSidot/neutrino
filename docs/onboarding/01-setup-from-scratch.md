# 01 — Setup & Quickstart

## 1. Requirements

| Dependency | Requirement |
|---|---|
| **OS / Arch** | Linux `x86_64` |
| **GPU** | NVIDIA `sm_86` (24 GiB, e.g. RTX 3090); kernels target `sm_86` explicitly |
| **Driver** | Working NVIDIA driver exposing `libcuda.so` |
| **Zig** | **`0.17.1`** (`build.zig.zon`). `0.16.x` fails on NVPTX kernels (`LLVM ERROR: NVPTX aliasee must be a non-kernel function definition`) |
| **`ptxas`** | Recommended (CUDA toolkit). Omit with `-Dcubin=false` to embed PTX for driver JIT |
| **Python 3** | Required only for `tools/*.py` (`check.py`, `qa.py`, `bench.py`, `doc_drift.py`) |

Verify toolchain and GPU headroom (keep peak VRAM `<= 22 GiB` on a 24 GiB card):

```sh
zig version        # 0.17.1
which ptxas        # optional if using -Dcubin=false
nvidia-smi
```

---

## 2. Model Weights

- **LLM (pick one):**
  - **Qwen4-35B-A3B:** GGUF shards (e.g. `UD-IQ4_XS` 2-shard split). Shard 2 (PLE tables) is auto-discovered alongside shard 1 or overridden via `.ple_path`.
  - **NemoChonk-Nano-95B-A7B (Mistral Large 5):** Native OCP `MXFP4` Safetensors snapshot directory (`~50 GiB` disk, cold experts mmap'd from host RAM; configure via `.nemochonk_dir` / `--nemochonk-dir`).
- **Optional auxiliary engines (all `0 MiB` VRAM at rest):**
  - **Vision:** `Qwen4-35B-A3B-mmproj-BF16.gguf` (`.mmproj`; auto-loaded if present at default path unless `--no-vision`).
  - **STT:** Cohere Transcribe 2.0 Nano GGUF (`.stt_model`; requires `-Denable-stt=true`).
  - **TTS:** VoXtream3 snapshot dir + Mimi safetensors + optional voices dir (`.tts_dir`, `.tts_mimi`; requires `-Denable-tts=true`).
  - **Audio Decide:** `Qwen-Audio-3.1-Jev-Tiny` `Q8_0` GGUF (`.jev_model`).
  - **Image Gen / Edit:** Qwen-Image-2.1 or Ideogram 4.6 `int8_convrot` DiT + text encoder + VAE + tokenizer (`.image_*`).

---

## 3. Build & Sanity Test

Verify CPU tests and NVPTX assembly:

```sh
zig build test
```

Compile `neutrino-serve` (binary output: `zig-out/bin/neutrino-serve`):

```sh
zig build build-serve -Dprofile=solo-32k -Dstrip=true
```

See [03 — Custom Builds](03-custom-builds.md) for all profiles (`full-1m`, `voice-1m`, `low-vram-elastic`, etc.) and `-D` overrides.

---

## 4. Configure & Run

`neutrino-serve` accepts `.zon` or `.json` via `--config` (full schema: [configs/serve.example.zon](../../configs/serve.example.zon)). Leading `~/` expands via `$HOME`; unknown fields fail fast. Precedence: `defaults < --config < CLI flags`.

Minimal `serve.zon`:

```zig
.{
    .host = "127.0.0.1",
    .port = 8081,
    .model = "/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    .ple = "mmap",
    .reasoning_effort = "high",
    .mtp = true,
}
```

Launch and verify:

```sh
./zig-out/bin/neutrino-serve --config serve.zon
```

```sh
curl -s http://127.0.0.1:8081/health | jq .
curl -s http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply OK"}],"max_tokens":16}' | jq .
```

Embedded dashboards: `GET /` (Web UI) and `GET /metrics`.

---

**Next:** [02 — Architecture & Concepts](02-concepts.md)
