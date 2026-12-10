---
id: 22
title: Dynamic VRAM budget & elastic MoE expert offloading (hot/cold cache + async PCIe prefetch)
status: CLOSED
priority: low
area: memory
target: lot8-serving
created: 2026-12-09
closed: 2026-12-10
---

## Description

Allow `neutrino-serve` to dynamically shrink and grow its VRAM footprint on the fly so small/medium sidecar models (STT, TTS, image generation) can share the RTX 3090 without stopping or reloading the LLM, while keeping decode as close to full speed as possible.

### Hardware constraints & measured baselines (RTX 3090, Qwen4-35B-A3B `UD-IQ4_XS`, 2026-12-10)
- **Weight anatomy**: routed MoE experts (`40 × 256 = 10,240` experts) = **`16,640 MiB` (`16.25 GiB`, 86.6 %)** (`1,664 KiB` = `1.625 MiB`/expert: `gate` `544 KiB` `IQ4_XS` + `up` `544 KiB` `IQ4_XS` + `down` `576 KiB` `Q4_K`). Fixed Non-MoE + MTP + KV/runtime = `~5.0 GiB` VRAM; host RAM = `58 GiB` available (plenty for a full `16.25 GiB` pinned mirror).
- **Measured PCIe Gen3 x16 & slab timings**:
  - Pinned DMA `cuMemcpyHtoDAsync`: **`12.90 GB/s`** (`132.1 µs` / expert; `~665 ms` to re-hydrate `8 GiB`).
  - **Zero-Copy PCIe `LDG.E.128`** (`cuMemHostAlloc(DEVICEMAP)`): **`12.64–12.73 GB/s` (`98.7 %` of DMA!)**, **`133.9–137.5 µs` / cold expert** — as fast as DMA+VRAM read (`136.3 µs`) with **zero CUDA Graph breaks, zero staging buffers, and zero inter-layer host sync**.
  - **Real VRAM release (`32 × 256 MiB` slabs)**: `cuMemFree` = **`49.8 ms`** (immediately returned to driver / `nvidia-smi`), `cuMemAlloc` = **`7.1 ms`** (no VMM complexity needed).
- **Measured Qwen4 MoE routing locality (`tools/moe_cache_sim.py`, `2048` tokens × `40` layers × `top-8` = `655,360` activations)**:
  - **75 % resident (`-4.06 GiB` freed)**: `99.13 %` hit (`2.8` misses/tok, `2.5` prom/tok in `Decay-LFU`) → **`~162 tok/s` `B=1`** (`-5 %` vs 100 % VRAM).
  - **50 % resident (`-8.12 GiB` freed)**: **`96.05 %` hit** (`12.7` misses/tok in `W-TinyLFU`, beating static oracle `95.60 %`) → **`~133 tok/s` `B=1`** (**`~190–210 tok/s` with MTP** via `#25` dedup amortization!).
  - **37.5 % resident (`-10.16 GiB` freed)**: **`92.37 %` hit** (`W-TinyLFU`) → **`~110 tok/s` `B=1`**.
  - **25 % resident (`-12.19 GiB` freed)**: **`84.97 %` hit** (`W-TinyLFU`, `+5.34 %` above static oracle!) → **`~82 tok/s` `B=1`**.
  - **MTP `token_id → experts` lookahead prefetch**: `67.0 %` precision on cold misses at 25 % VRAM (`-2.8` misses/tok = `-375 µs/tok` hidden during `blk.40` draft).

### Selected Architecture (100 % Bit-Exact, Zero CUDA Graph Breaks)
1. **Expert indirection table (`expert_ptrs[40][256][3]`, `240 KiB` VRAM)**:
   - Hot experts point to their slot in `128 MiB` elastic VRAM slabs (`cuMemAlloc`); cold experts point directly to `host_dev_ptr` (`cuMemHostAlloc(DEVICEMAP)`).
   - 0 % speed regression at 100 % resident; CUDA Graphs (`phases_graph`) stay 100 % valid when experts move or slabs shrink/grow.
2. **Elastic `128 MiB` VRAM Slabs + Auto-Guard (`POST /v1/vram/budget`)**:
   - Shrink (`-4` to `-12 GiB`) in `< 50 ms` on demand or automatically via `cuda.memInfo()` pressure guard (`<= 21.5 GiB` card total); re-hydrate in `< 0.7 s` once sidecar workloads finish.
3. **Adaptive `auto` Multi-Policy Cache + Double-Stream Async Overlap (`copy_stream`)**:
   - Exposes `"auto"` (default shadow-bandit `< 3 µs/tok` switching between `W-TinyLFU` for max hit rate and `Decay-LFU` for 2–7× lower PCIe promotion traffic), `"wtinylfu"`, `"decay_lfu"`, `"lru"`, `"pinned"`.
   - Automatic scan-resistant freeze during chunked prefill (`r = 32..64`).
   - All promotions (`RAM → VRAM slab`) and MTP `token_id → experts` lookahead prefetches (auto-enabled at `<= 50 %` resident) run asynchronously on a dedicated `copy_stream` overlapped with GPU compute, leveraging MTP & multi-client MoE deduplication to amortize PCIe reads across multiple tokens.

### Exit criteria
- 0% speed regression when running alone (100% resident experts).
- Dynamically freeing 4–8 GiB via API / Auto-Guard returns real VRAM to other CUDA processes (`nvidia-smi` verified in `< 100 ms`) and re-expands cleanly with **100 % bit-exact** outputs (identical logits/KL/top-1).

## Log

- 2026-12-09 created (OPEN)
- 2026-12-10 research complete: measured PCIe Gen3 x16 Zero-Copy (`12.7 GB/s = 98.7%` DMA), `cuMemFree` 8 GiB (`49.8 ms`), and Qwen4 MoE routing trace (`W-TinyLFU` `96.05%` hit at 50% VRAM / `84.97%` at 25%, MTP `token_id` prefetch `67%` precision at 25%). Design finalized around `expert_ptrs` + `128 MiB` slabs + Zero-Copy + `auto` (`W-TinyLFU`/`Decay-LFU`) + double-stream overlap + MTP amortization.
- 2026-12-10 closed (CLOSED): Implemented `-Delastic-vram=true` (`resolve.zig`, `layout.zig`, `abi.zig`, `engine/root.zig`, `layer.zig`, `prefill.zig`), `ElasticExpertPool` (`src/serve/elastic_moe.zig`, `160 x 104 MiB` slabs + `16.25 GiB` pinned Zero-Copy mirror + `copy_stream` 1-step quarantine + `auto`/`W-TinyLFU`/`Decay-LFU`/`LRU`/`pinned`), `ContinuousScheduler.setVramBudget`, and `GET/POST /v1/vram/budget`. Verified on RTX 3090 (`test-qwen4-elastic`): 100% resident `171.0 tok/s` (`21,257 MiB`, 0% regression), hot shrink `-4,160 MiB` in `51.0 ms` (`17,097 MiB`), hot shrink `-8,320 MiB` in `53.3 ms` (`12,937 MiB`), hot grow back in `690.7 ms` (`171.0 tok/s`), all 32/32 100% bit-exact.

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
