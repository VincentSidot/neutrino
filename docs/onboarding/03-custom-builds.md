# 03 — Custom Builds (Compile Exactly What You Want)

Because `neutrino` specializes kernel layouts, KV quantization, slot counts, and auxiliary backends at `comptime`, you choose the exact feature set you want when running `zig build`.

You have two ways to configure a build:
1. **Pick a named profile** from `profiles/*.zon` (`-Dprofile=<name>`).
2. **Override or combine explicit `-D` flags** (explicit flags always override profile values).

---

## 1. Built-in Profiles (`zig build profiles`)

List all profiles anytime with:

```sh
zig build profiles
```

| Profile | Slots | Max Context | KV Mode | Elastic VRAM | STT & TTS | Best For |
|---|---|---|---|---|---|---|
| `solo-32k` | `1` | `32,768` | SealKV `q4_1` (VRAM) | Off | Off | Fastest single-client chat/coding with MTP |
| `solo-1m` | `1` | `1,048,576` | SealKV `q4_1` + Host RAM + 2048 hot blocks | Off | Off | Single-client ultra-long context (up to 1M tokens) |
| `full-1m` | `4` | `1,048,576` | SealKV `q4_1` + Host RAM + 512 hot blocks | **On** | Off | Multi-client server (e.g. `tau` + sub-agents + Web UI) |
| `voice-1m` | `4` | `1,048,576` | SealKV `q4_1` + Host RAM + 512 hot blocks | **On** | **On** | Full multimodal stack (LLM + Vision + STT + TTS + Jev + Image Gen) |
| `low-vram-elastic` | `4` | `65,536` | SealKV `q4_1` + Host RAM + 1024 hot blocks | **On** | Off | Sharing the GPU with Blender, games, or other CUDA apps |

> **Note:** Vision (`mmproj`), Audio Decide (`Jev-Tiny`), and Image Gen/Edit are always compiled into `neutrino-serve` (they hold `0 MiB` VRAM unless configured and called). Only **STT** (`-Denable-stt=true`) and **TTS** (`-Denable-tts=true`) are compile-time opt-ins because they carry larger dedicated NVPTX kernel sets.

---

## 2. Complete `-D` Build Options Reference

### Model & Precision
| Flag | Default | What It Controls |
|---|---|---|
| `-Dprofile=<name\|path>` | *(none)* | Loads defaults from `profiles/<name>.zon` or any `.zon` path |
| `-Dtarget-model=<name>` | `toy` | Target for `run`, `test`, `ptx`, `sass`, `assemble` (`toy`, `inkling2_mini`, `qwen4_35b_a3b`, `qwen4_mtp`) |
| `-Dact-bits=8\|16` | `16` | Activation quantization for `dp4a`: `8` for Qwen4 headline speed, `16` for Inkling reference parity |

### Concurrency, Batching & Context
| Flag | Default | What It Controls |
|---|---|---|
| `-Dmax-slots=<N>` | `1` | Active concurrent sequence slots. `1` compiles `SoloSession`; `> 1` compiles `ContinuousScheduler` (paged multi-client + CoW radix + queued requests) |
| `-Dmax-rows=<N>` | `1` | Token rows processed per decode step (`4` for solo MTP, `6` for multi-client / MTP `K<=5`) |
| `-Dprefill-rows=<N>` | `32` | Batched prefill chunk size (up to `1024`; `1024` gives peak prefill throughput, `256` uses less scratch VRAM) |
| `-Dmax-ctx=<N>` | `0` | Context length override in tokens (`0` = model default; e.g. `32768`, `65536`, `1048576`) |

### KV Cache & Elastic VRAM
| Flag | Default | What It Controls |
|---|---|---|
| `-Dkv-q4-1=true` | `false` | SealKV 4-bit (`RHT256 + q4_1 + Sink16`, `3.2×` smaller than F16) — recommended for Qwen4 |
| `-Dkv-q8-0=true` | `false` | 8-bit KV cache (`q8_0`, `~3×` smaller than F16) — alternative if you prefer 8-bit over 4-bit |
| `-Dkv-host=true` | `false` | Store full-context KV in zero-copy pinned host RAM (required for 256k–1M context) |
| `-Dkv-hot-blocks=<N>` | `0` | Per-QSA-layer VRAM hot LRU cache in 4-token blocks when `-Dkv-host=true` (e.g. `512`, `1024`, `2048`) |
| `-Delastic-vram=true` | `false` | Enable dynamic MoE expert VRAM slabs + pinned host mirror (`--auto-vram`, `--vram-ceiling`, `/v1/vram/budget`) |

### Speculative Decoding (MTP)
| Flag | Default | What It Controls |
|---|---|---|
| `-Dmtp-head-q4k=true` | `false` | Requantize MTP draft LM head to full-vocab SoA `Q4_K` (`~273 MiB` VRAM, zero language bias) |
| `-Dmtp-draft-vocab=<N>` | `0` | Vocabulary prefix shortlist for MTP draft head (`0` = full vocab; `65536` is standard in profiles) |

### Audio Backends & Build Speed
| Flag | Default | What It Controls |
|---|---|---|
| `-Denable-stt=true` | `false` | Compile native NVPTX Cohere Transcribe 2.0 Nano STT kernels into `neutrino-serve` |
| `-Denable-tts=true` | `false` | Compile native NVPTX VoXtream3 + Mimi Streaming TTS kernels into `neutrino-serve` |
| `-Dfast-host=true` | `false` | Build host binary in `.Debug` (`~8 s` rebuild) while GPU NVPTX kernels stay `.ReleaseFast` |
| `-Dstrip=true` | `false` | Strip debug symbols from `ReleaseSafe` `neutrino-serve` (`~10 s` faster build) |
| `-Dcubin=false` | `true` (if `ptxas` found) | Embed raw PTX instead of `ptxas`-assembled cubin (JIT-compiled by NVIDIA driver at load time) |
| `-Dclock=true` | `false` | Instrument kernels with SM cycle counters for `tools/clock_table.py` (benchmarking only) |
| `-Dpack=false` | `true` | Launch small fused phases individually so `nsys` can time each one separately (profiling only) |

---

## 3. Concrete Build Recipes

### Recipe A: Fastest possible solo coding/chat server (32k ctx)
```sh
zig build build-serve -Dprofile=solo-32k -Dstrip=true
```

### Recipe B: Full daily-driver server (1M ctx, multi-client, Elastic VRAM, Vision, Voice STT+TTS, Jev, Image Gen)
```sh
zig build build-serve -Dprofile=voice-1m -Dstrip=true
```

### Recipe C: Solo 32k, but with native STT + TTS enabled (override a profile!)
```sh
zig build build-serve -Dprofile=solo-32k -Denable-stt=true -Denable-tts=true
```

### Recipe D: Multi-client 128k context with Elastic VRAM, no audio, custom prefill chunk
```sh
zig build build-serve \
  -Dprofile=full-1m \
  -Dmax-ctx=131072 \
  -Dprefill-rows=512
```

### Recipe E: Fast host-code iteration while developing HTTP/scheduler features (`~8 s`)
```sh
zig build build-serve -Dprofile=solo-32k -Dfast-host=true
```

### Recipe F: Build & run unit tests for Inkling 2 Mini
```sh
zig build test -Dtarget-model=inkling2_mini
```

### Recipe G: Custom reusable `.zon` profile
You can save your own profile anywhere and pass its path:
```sh
zig build build-serve -Dprofile=my-custom-profile.zon
```

---

**Next:** [04 — Usage & Testing](04-usage-and-testing.md)
