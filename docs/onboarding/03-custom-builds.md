# 03 — Custom Builds

`neutrino` specializes scheduler mode, KV layout, context ceiling, and audio backends at `comptime`. Select a base profile (`-Dprofile=<name|path>`) and override any field with explicit `-D` flags.

---

## 1. Built-in Profiles (`zig build profiles`)

| Profile | Slots | `max_rows` | `prefill_rows` | `max_ctx` | KV Tier | Elastic VRAM | STT/TTS | Target Use |
|---|---|---|---|---|---|---|---|---|
| `solo-32k` | 1 | 4 | 1024 | 32k | SealKV `q4_1` (VRAM) | Off | Off | Max-speed single-client + MTP |
| `solo-1m` | 1 | 4 | 1024 | 1M | SealKV `q4_1` + Host + 2048 LRU | Off | Off | Single-client 1M context |
| `full-1m` | 4 | 6 | 1024 | 1M | SealKV `q4_1` + Host + 512 LRU | On | Off | Multi-client + Elastic VRAM |
| `voice-1m` | 4 | 6 | 1024 | 1M | SealKV `q4_1` + Host + 512 LRU | On | **On** | Full multimodal + voice stack |
| `low-vram-elastic` | 4 | 4 | 256 | 64k | SealKV `q4_1` + Host + 1024 LRU | On | Off | Coexisting with other GPU workloads |

**NemoChonk-Nano-95B-A7B**, Vision, Jev-Tiny, and Image Gen/Edit are always compiled in (`0 MiB` VRAM unless configured/invoked; pass `-Doptimize=ReleaseFast` when serving NemoChonk for peak AVX2 cold-expert throughput). Only STT (`-Denable-stt=true`) and TTS (`-Denable-tts=true`) are compile-time opt-ins.

---

## 2. `-D` Build Options Matrix

### Model & Precision
| Flag | Default | Effect |
|---|---|---|
| `-Dprofile=<name\|path>` | *(none)* | Load defaults from `profiles/<name>.zon` or a `.zon` file path |
| `-Dtarget-model=<name>` | `toy` | Target for `run`, `test`, `ptx`, `sass`, `assemble` (`toy`, `inkling2_mini`, `qwen4_35b_a3b`, `qwen4_mtp`) |
| `-Dact-bits=8\|16` | `16` | Activation quantization for `dp4a` (`8` for Qwen4 speed, `16` for Inkling reference parity) |
| `-Dmoe-g8i8=true` | `false` | Use Ampere-native 2.0625 bpw `Gauss8D-i8-63` (`g8i8`) routed MoE experts for Qwen4-35B-A3B |

### Scheduling, Batching & Context
| Flag | Default | Effect |
|---|---|---|
| `-Dmax-slots=<N>` | `1` | `1` compiles `SoloSession`; `> 1` compiles `ContinuousScheduler` (paged multi-client + CoW radix) |
| `-Dmax-rows=<N>` | `1` | Rows per decode step (`4` solo MTP, `6` multi-client / MTP `K<=5`) |
| `-Dprefill-rows=<N>` | `32` | Batched prefill chunk cap (up to `1024`) |
| `-Dmax-ctx=<N>` | `0` | Context ceiling override in tokens (`0` = model default) |

### KV Cache & Elastic MoE
| Flag | Default | Effect |
|---|---|---|
| `-Dkv-q4-1=true` | `false` | SealKV 4-bit (`RHT256 + q4_1 + Sink16`, `3.2×` smaller than F16) |
| `-Dkv-q8-0=true` | `false` | 8-bit KV (`q8_0`, `~3×` smaller than F16) |
| `-Dkv-host=true` | `false` | Zero-copy pinned host RAM KV store (required for 256k–1M ctx) |
| `-Dkv-hot-blocks=<N>` | `0` | Per-QSA-layer VRAM LRU size in 4-token blocks when `-Dkv-host=true` |
| `-Delastic-vram=true` | `false` | Dynamic `104 MiB` MoE VRAM slabs + pinned host mirror |

### MTP Speculative Decoding
| Flag | Default | Effect |
|---|---|---|
| `-Dmtp-head-q4k=true` | `false` | Requantize MTP draft LM head to full-vocab SoA `Q4_K` (`~273 MiB` VRAM, zero language bias) |
| `-Dmtp-draft-vocab=<N>` | `0` | Vocabulary prefix shortlist for MTP draft head (`0` = full vocab; `65536` in standard profiles) |

### Audio, Build Speed & Profiling
| Flag | Default | Effect |
|---|---|---|
| `-Denable-stt=true` | `false` | Embed native NVPTX Cohere2 STT kernels |
| `-Denable-tts=true` | `false` | Embed native NVPTX VoXtream3 + Mimi TTS kernels |
| `-Dfast-host=true` | `false` | `.Debug` host binary (`~8 s` rebuild) while GPU kernels stay `.ReleaseFast` |
| `-Dstrip=true` | `false` | Strip debug info from `ReleaseSafe` `neutrino-serve` (`~10 s` faster build) |
| `-Dcubin=false` | `true` (if `ptxas` present) | Embed raw PTX instead of `ptxas`-assembled cubin |
| `-Dclock=true` | `false` | SM cycle counter instrumentation for `tools/clock_table.py` |
| `-Dpack=false` | `true` | Unpack small fused phases for per-phase `nsys` timing |

---

## 3. Recipes

```sh
# Max-speed solo 32k
zig build build-serve -Dprofile=solo-32k -Dstrip=true

# Full multimodal + voice 1M
zig build build-serve -Dprofile=voice-1m -Dstrip=true

# Solo 32k + native STT/TTS (profile override)
zig build build-serve -Dprofile=solo-32k -Denable-stt=true -Denable-tts=true

# Custom multi-client 128k with smaller prefill scratch
zig build build-serve -Dprofile=full-1m -Dmax-ctx=131072 -Dprefill-rows=512

# Fast host iteration (~8 s rebuild)
zig build build-serve -Dprofile=solo-32k -Dfast-host=true

# Custom .zon profile file
zig build build-serve -Dprofile=path/to/custom.zon
```

---

**Next:** [04 — Usage & Verification](04-usage-and-testing.md)
