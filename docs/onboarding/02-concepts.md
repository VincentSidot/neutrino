# 02 — Architecture & Concepts

## 1. Pure-Zig NVPTX (`Zig -> PTX -> SASS`)

No CUDA C++, `nvcc`, cuBLAS, or external kernel libraries:
- Device kernels are written in Zig (`export fn ... callconv(.kernel) void`), compiled via `-target nvptx64-cuda -mcpu=sm_86`, assembled by `ptxas` into cubins, and embedded into the host binary (or embedded as PTX with `-Dcubin=false`).
- Host execution talks directly to `libcuda` (`src/cuda/`).
- Hand-tuned fusion, explicit vectorised loads (`LDG.E.128`), `IDP4A`/`HMMA`/`IMMA`, and zero-spill register budgets target the RTX 3090's 936 GB/s HBM decode ceiling.

---

## 2. `comptime` Model-as-Data

Models are declared at `comptime` as sequences of reusable blocks (`src/blocks/ops/`, `src/models/`) wired into a generic `ServeSpec` engine (`src/serve/`, `src/engine/`). The same engine runs both **Inkling 2 Mini** (`NVFP4` MoE) and **Qwen4-35B-A3B** (`UD-IQ4_XS`).

Because dimensions, slot counts, KV format, and context ceiling are `comptime` parameters, register layouts, shared memory, and scheduler types (`SoloSession` vs `ContinuousScheduler`) are specialized at compile time — making those choices build-time `-D` flags ([03 — Custom Builds](03-custom-builds.md)).

---

## 3. Qwen4-35B-A3B Execution Model

- **Hybrid GDN + Sparse QSA:** Recurrent Gated DeltaNet layers carry fixed-size state; only QSA layers allocate KV cache.
- **MoE (`A3B`):** Sparse expert routing keeps active parameters per token small while total weights exceed 24 GiB if kept unquantized/unmanaged.
- **PLE (Per-Layer Embeddings):** Streamed from shard 2 on host (`mmap`, `prefetch`, or `direct`), keeping PLE off VRAM.
- **Native MTP (`blk.40`):** Built-in draft head predicts multiple tokens verified losslessly in a single batched forward pass (exact distribution, no drift).

---

## 3b. NemoChonk-Nano-95B-A7B (Mistral Large 5) Execution Model

- **Shortcut Latent MoE (`shortcut_moe_pos1 = true`):** Unlike standard sequential MoE, the router and 512 native OCP `MXFP4` routed experts (`top-10`, 768-dim latent bottleneck) read the pre-attention residual stream, allowing cold experts to execute concurrently on CPU AVX2 / PCIe DMA while GPU attention (32 `H=3` GDP linear layers + 8 NoPE MQA layers) and the dense shared expert run.
- **W-TinyLFU Hot Slab Cache, Zero-Stall Async Swap & `ColdPolicy`:** Dynamic VRAM slabs (`~3.19 MiB` each) adapt continuously on a dedicated `.non_blocking` `copy_stream` with zero decode stalls, prefill-histogram warm-start, and 3 desktop-ergonomic CPU/GPU budgets (`--nemochonk-cold-policy`: `silent` = 0 CPU workers 100% PCIe→GPU, `balanced` = 3–4 quiet CPU cores + PCIe split, `max` = full CPU+PCIe overlap).
- **1M Context All-in-VRAM (`DSA` + `SealKV`):** 32 GDP layers use a fixed `30.2 MiB` FP32 state; the 8+1 NoPE MQA layers use a 4-head `int8` DSA Lightning Indexer (`topk = 2048`, `1.16 GiB` @ 1M) paired with pure-warp Split-K `SealKV` (`RHT256 + Q4_1 + F32 Sink16`, `2.81 GiB` @ 1M) — keeping full `1,048,576`-token context resident under `22 GiB` VRAM alongside `3,432+` hot expert slabs.
- **Native MTP-3 & Adaptive Depth (`K in {1..3}`):** `mtp_layers.0` (with pinned hot slabs and a `432 MiB` `Q4_0` draft LM head) adapts draft depth from `top1 - top2` logit margin and verifies losslessly via exact GDP state snapshots & rollback.
- **Ephemeral Layer-Streamed Pixtral Vision (`0 MiB` at rest):** Auto-detected from shard 3 (`consolidated-00003-of-00004.safetensors`), streams `2 × 55.3 MiB` `Q8_0` layer weights (`~135 MiB` peak VRAM delta, zero hot-slab eviction) and injects visual embeddings directly into NoPE batched prefill via `LlmBackend.prefillMultimodal`.

---

## 4. 3-Tier KV Cache, SealKV & Zero-Invalidation Prefix Sharing

- **L1 (VRAM):** SealKV (`-Dkv-q4-1=true`: `RHT256` rotation + asymmetric `q4_1` blk32 + 16-token F16 sink, `3.2×` smaller than F16) or `q8_0` (`-Dkv-q8-0=true`).
- **L2 (Pinned Host RAM + VRAM Hot LRU):** `-Dkv-host=true -Dkv-hot-blocks=N` stores full 1M-token KV pages in zero-copy pinned host memory with a per-QSA-layer VRAM LRU of 4-token blocks.
- **L3 (NVMe Cold Store):** `.kv_disk_dir` persists KV pages keyed by `cache_namespace` across evictions and restarts.
- **CoW Radix Cache & Free Fork/Merge:** Identical prefixes share pages across slots; `POST /v1/sessions/:id/fork` forks in `< 1 ms` CoW.
- **Zero-invalidation tool restriction:** `allowed_tools` / `tool_mode` mask the sampler instead of mutating position-0 system prompts.

---

## 5. Elastic MoE & `VramArbiter` (`0 MiB` at Rest)

- **Elastic MoE (`-Delastic-vram=true`):** Partitions MoE experts into `104 MiB` VRAM slabs backed by a zero-copy pinned host mirror. Resizes dynamically in ~50 ms under `--auto-vram` / `--vram-ceiling` or explicit `POST /v1/vram/budget`.
- **`VramArbiter`:** All auxiliary engines stay at **`0 MiB` VRAM at rest** and arbitrate headroom dynamically against Elastic MoE:
  - **Vision (`mmproj`, INT8 `RHT128`)** — ephemeral per image request.
  - **STT (Cohere Transcribe 2.0 Nano `Q4_K`)** — warm-cached with `.stt_ttl_s`.
  - **Streaming TTS (VoXtream3 + Mimi)** — word-in/PCM-out CUDA-graphed streaming, 6-slot style LRU, `.tts_ttl_s`.
  - **Audio Decide (`Qwen-Audio-3.1-Jev-Tiny` `Q8_0`)** — EOU / barge-in / mood, `.jev_ttl_s`.
  - **Image Gen / Edit (Qwen-Image-2.1 & Ideogram 4.6 `int8_convrot`)** — ephemeral stage-by-stage (TE → DiT → VAE), returns to `0 MiB` immediately.

---

## 6. Pairing with `tau`

`neutrino-serve` is strictly an inference server. The companion `tau` repository provides the agent daemon, scriptable CLI, REPL, and voice TUI wired natively to `neutrino`'s sampler masks, CoW forks, L3 cache namespaces, VRAM budget API, and audio endpoints.

---

**Next:** [03 — Custom Builds](03-custom-builds.md)
