# 02 — Core Concepts

This guide explains the key architectural ideas behind `neutrino` so you can make informed decisions when choosing build profiles, tuning VRAM, or using its APIs.

---

## 1. Pure-Zig NVPTX (`Zig -> PTX -> SASS`)

`neutrino` does **not** use CUDA C++, `nvcc`, cuBLAS, or FlashAttention libraries.
- GPU kernels are written in pure Zig (`export fn ... callconv(.kernel) void`) and compiled with Zig's NVPTX backend (`-target nvptx64-cuda -mcpu=sm_86`) into PTX.
- At build time, `ptxas` assembles that PTX into `sm_86` cubin images embedded directly into the `neutrino-serve` binary (or embedded as PTX if `-Dcubin=false`).
- On the host side, Zig calls the CUDA Driver API (`libcuda`) directly.

Why? Total control over kernel fusion, register pressure, vectorised loads (`LDG.E.128`), and instruction mix (`IDP4A`, `HMMA`/`IMMA`) — letting a single RTX 3090 approach its 936 GB/s HBM decode ceiling.

---

## 2. Models as `comptime` Data

Instead of hard-coding one model per codebase, a model in `neutrino` is described at `comptime` as a sequence of reusable blocks (`src/blocks/ops/`, `src/models/`).
- The engine (`src/serve/scheduler.zig`, `src/engine/`) is parameterized by `ServeSpec`.
- Two radically different architectures run on the same engine:
  - **Inkling 2 Mini** (`NVFP4` MoE) — the original latency-bound fusion target.
  - **Qwen4-35B-A3B** (`UD-IQ4_XS`) — the active multimodal serving target.

Because dimensions, context ceilings, KV formats, and slot counts are known at `comptime`, `neutrino` specializes kernel register layouts, shared memory, and host schedulers at compile time. That is why **changing context size, slot count, or KV quantization is a build-time choice** (covered in [03 — Custom Builds](03-custom-builds.md)).

---

## 3. How Qwen4-35B-A3B Fits and Flies on One RTX 3090

Qwen4-35B-A3B is a hybrid architecture with four components that `neutrino` handles specifically:

1. **GDN (Gated DeltaNet) recurrent layers + Sparse QSA (Query-Sparse Attention) layers:**
   Most layers are fixed-state recurrent GDN layers; only a subset are QSA attention layers that need a KV cache.
2. **MoE (Mixture of Experts):**
   Only a small subset of experts activates per token (`A3B` = ~3B active parameters out of 35B).
3. **PLE (Per-Layer Embeddings):**
   Large embedding tables streamed via `mmap` (or `prefetch`/`direct`) from shard 2, keeping them off precious VRAM.
4. **Native MTP (`blk.40`, Multi-Token Prediction):**
   A built-in draft head predicts multiple future tokens per step, verified losslessly in one batched forward pass — boosting single-client decode from `~185 tok/s` up to `241–343 tok/s`.

---

## 4. KV Cache Tiers & SealKV (32k to 1M Context)

Context length is controlled by three composable tiers:

- **L1 — In-VRAM KV (`SealKV q4_1` or `q8_0`):**
  With `-Dkv-q4-1=true`, QSA KV vectors are rotated (`RHT256`) and quantized to asymmetric 4-bit (`q4_1`) with a 16-token F16 sink (`3.2×` smaller than F16). In `solo-32k`, the entire 32k KV cache stays in VRAM for maximum speed.
- **L2 — Zero-Copy Pinned Host RAM + VRAM Hot LRU (`-Dkv-host=true -Dkv-hot-blocks=N`):**
  To reach **1M tokens** on a 24 GiB card, full KV pages live in pinned host RAM while the hottest 4-token blocks stay cached in VRAM (`kv_hot_blocks` per QSA layer).
- **L3 — NVMe Disk Cold Store (`.kv_disk_dir`):**
  Optional on-disk persistence keyed by `cache_namespace`. After a server restart or eviction, reloading cached prefixes from NVMe is much faster than re-prefilling.

### Copy-on-Write Radix Prefix Cache & Free Fork/Merge
- Identical prompt prefixes share KV pages automatically across requests.
- `POST /v1/sessions/:id/fork` forks a live session in `< 1 ms` (Copy-on-Write) without duplicating KV memory — heavily used by `tau fork` and `tau distill`.
- Dynamic tool restrictions (`allowed_tools` / `tool_mode`) mask the sampler instead of rewriting the system prompt at position 0, giving **0-token KV invalidation**.

---

## 5. Elastic MoE VRAM & `VramArbiter` (`0 MiB` at Rest)

A 35B MoE model + 1M context + Vision + STT + TTS + Jev + Image Gen cannot all sit in 24 GiB simultaneously. `neutrino` solves this with two cooperating mechanisms:

1. **Elastic MoE (`-Delastic-vram=true`):**
   MoE expert weights are partitioned into `104 MiB` VRAM slabs backed by a zero-copy pinned host mirror. `neutrino` can dynamically shrink or grow the MoE VRAM budget in ~50 ms (either automatically via `--auto-vram` + `--vram-ceiling`, or on demand via `POST /v1/vram/budget` when an external tool like Blender needs GPU memory).
2. **`VramArbiter` & Ephemeral Auxiliary Engines:**
   Every non-LLM engine holds **`0 MiB` VRAM at rest**:
   - **Vision (`mmproj`, INT8 `RHT128`)** — loads on image input, frees immediately or after TTL.
   - **STT (Cohere Transcribe 2.0 Nano `Q4_K`)** — `0 -> ~0.85 GiB`, configurable idle TTL (`.stt_ttl_s`).
   - **Streaming TTS (VoXtream3 + Mimi)** — `0 -> ~0.72–0.94 GiB`, word-in/PCM-out streaming with 6-slot style LRU (`.tts_ttl_s`).
   - **Audio Decide (`Qwen-Audio-3.1-Jev-Tiny` `Q8_0`)** — `0 -> ~800 MiB`, `~9.7 ms` E2E for End-of-Utterance, barge-in, and mood detection (`.jev_ttl_s`).
   - **Image Gen / Edit (Qwen-Image-2.1 & Ideogram 4.6 `int8_convrot`)** — runs stage-by-stage (Text Encoder → DiT → VAE) and returns to **`0 MiB`** immediately.

When an auxiliary engine needs VRAM, `VramArbiter` transparently shrinks Elastic MoE to stay under `.vram_ceiling` (default `22,000 MiB`), runs the auxiliary workload, and restores MoE slabs afterward.

---

## 6. How `neutrino` Pairs with `tau`

`neutrino-serve` is a pure inference server (HTTP/1.1 + SSE). It has no agent loop, no shell tools, and no session tree on disk.
Its companion repo **`../tau`** provides the agent harness (`tau daemon`, `tau` CLI, `tau chat`, `tau voice`) that natively wires into `neutrino`'s extensions:
- `allowed_tools` / `tool_mode` for zero-invalidation read-only/plan modes,
- `/v1/sessions/:id/fork` for `tau fork` and `tau distill`,
- `/v1/vram/budget` for automatic GPU handoff to custom `.zon` tools,
- `/v1/audio/{transcriptions,speech/stream,decide}` for low-latency hands-free voice.

---

**Next:** [03 — Custom Builds](03-custom-builds.md)
