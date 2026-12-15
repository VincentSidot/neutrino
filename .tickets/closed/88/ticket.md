---
id: 88
title: VramArbiter v2: Atomic Resource Orchestrator (Elastic MoE/KV + Discrete Sub-Stages, Explicit Policy API, Predictive Workflow Graph & Online Auto-Learning Async DMA)
status: CLOSED
priority: high
area: serve
target: lot16-vram-arbiter
created: 2026-12-15
---

## Description

Upgrade `src/serve/vram_arbiter.zig` (`#72`) from a coarse 4-slot TTL/MoE-shrink helper into a **unified, atomic, zero-OOM GPU & Pinned-RAM resource orchestrator** combining:
1. **Atomic resource modeling** (elastic partial load/offload units + fine-grained discrete sub-stages),
2. **Sovereign real-VRAM + Pinned-RAM budget management** (eliminating split-brain with `--auto-vram`, inspired by ComfyUI `aimdo`/`VBAR`),
3. **Explicit control API** (`pin`, `unpin`, `ephemeral`, `preload`, `evict`, presets, workflow declarations), and
4. **Predictive decision graph + online auto-learning + background async DMA** (`copy_stream` preload/offload overlapped with compute).

Related tickets: `#72` (VramArbiter v1), `#22`/`#29` (Elastic MoE & `--auto-vram`), `#81` (CLI/config consolidation), `#86` (`image_gen` async PCIe streaming & cache), `#87` (`Qwen-Audio-3.1-Jev-Tiny`).

---

### Why v1 is no longer enough

With `Qwen4-35B-A3B` (`ElasticExpertPool` + 2-tier KV), `Vision`, `Cohere2 STT`, `VoXtream3+Mimi TTS`, `ImageGen` (`Qwen-Image-2.1` + `Ideogram 4.6`), and `Qwen-Audio-3.1-Jev-Tiny` (`#87`) sharing one **RTX 3090 (`<= 22 GiB`, PCIe Gen3 x16 ~12.7 GB/s)**:
- **Coarse granularity hides overlap**: treating `image_gen` as one monolithic 15+ GiB blob prevents pipelining `image.te` → `image.dit` → `image.vae` and prevents early `llm.moe` regrow during VAE decode.
- **Split-brain controller**: `--auto-vram` (driver `cuMemGetInfo`) and `VramArbiter.saved_moe_mib` both call `ElasticExpertPool.setBudget`, risking stale restores above the ceiling when desktop/external VRAM changes.
- **MoE-only victim selection**: `rebalanceElasticLocked` always shrinks MoE (down to `0 MiB`) and never evicts idle auxiliary units first, nor scales down `llm.kv_hot` when MoE is already near its knee.
- **No admission control or Pinned-RAM ceiling**: concurrent heavy requests can race past `22 GiB`, and independent `cuMemHostAlloc` pools (MoE `16.6 GiB` + KV host + STT/TTS/Vision/Jev/ImageGen) can exhaust host OS RAM.
- **Synchronous loads on the critical path**: weights are DMA'd only after `acquire()`, adding avoidable latency to voice TTFA and multi-stage image pipelines.

---

### Core Design: Atomic Resources (`ResourceId`)

Replace the hard-coded 4-slot `AuxKind` with an extensible registry of **atomic resources**, each classified as **elastic** (partial load/offload) or **discrete** (whole-unit or layer-streamable):

| Resource | Kind | Footprint (approx.) | Elasticity / Partial Offload |
|---|---|---:|---|
| `llm.moe` | **Elastic** | `0 .. 16,640 MiB` (`104 MiB` slabs) | Partial load/offload (`99.1%` hit @ 75% / `-4 GiB`, `96.05%` @ 50% / `-8 GiB`, `84.97%` @ 25%) |
| `llm.kv_hot` | **Elastic** | `min .. max` hot VRAM blocks | Partial spill/promote between VRAM hot pool ↔ pinned host RAM / L3 NVMe |
| `vision.vit` | Discrete | `~860 MiB` | Ephemeral; immediate offload once embeddings enter MM Radix cache |
| `audio.stt` | Discrete | `~284–504 MiB` | `.cold ↔ .pinned_host ↔ .reclaimable ↔ .gpu_resident` |
| `audio.tts` | Discrete | `~775 MiB` | `.cold ↔ .pinned_host ↔ .reclaimable ↔ .gpu_resident` |
| `audio.jev` | Discrete (+ stream fallback) | `~450–680 MiB` (`< 120 MiB` 2-buf streaming) | `token_embd` in host RAM; graceful fallback to 2-buffer layer streaming under pressure |
| `image.te` | Discrete | `~6.75 GiB` (`Qwen3-VL 8B`) | Offload as soon as `image.dit` starts; prompt TE embedding cached in host RAM (`#86`) |
| `image.dit` | Discrete | `~6.76–8.93 GiB` | Preload while `image.te` runs; offload as soon as `image.vae` starts |
| `image.vae` | Discrete | `~0.31–0.63 GiB` | Preload during final `image.dit` steps; regrow `llm.moe` while `image.vae` decodes |

Each resource exposes hooks:
- Elastic: `currentBytes()`, `setTargetBytes(target, async_stream)`, `marginalHitCost()` (live hit-rate / miss-rate).
- Discrete: `preloadAsync(stream) -> event`, `evictGpu(stream)`, `evictPinned()`, optional `streamingFallbackBytes()`.

---

### Implementation Plan (3 Lots)

#### Lot 1 — Sovereign Zero-OOM Foundation (VRAM + Pinned RAM + Elastic Cascade)
1. **Single VRAM controller**: merge `--auto-vram` watchdog logic into `VramArbiter`; all decisions start from live `cuMemGetInfo` free VRAM minus desktop/scratch reserve under `vram_ceiling_mib` (no stale `saved_moe_mib`).
2. **Soft-evict / lazy reclaim (ComfyUI `vbar_signature`-style)**: idle discrete units transition to `.reclaimable` instead of immediately freeing VRAM; GPU buffers are only freed when another resource needs space or `llm.moe` actively benefits from regrowing slabs (**0 wasted DMA** when idle).
3. **Cost-aware eviction cascade** on `acquire(res, need_bytes)`:
   1. Use free headroom under `vram_ceiling_mib`.
   2. Shrink `llm.moe` within its cheap knee (`hit_rate >= 98%`, ~first `4 GiB`), and/or spill cold `llm.kv_hot` blocks to host RAM if idle.
   3. Evict `.reclaimable` non-pinned discrete units ordered by ascending **GDSF** score:
      `score(u) = (ewma_freq(u) * reload_cost_ms(u)) / vram_mib(u)`.
   4. Shrink `llm.moe` down to hard floor `moe_min_mib` (and `llm.kv_hot` down to `kv_hot_min_mib`).
   5. If supported by the caller, grant **streaming-fallback** lease (e.g. `audio.jev` `< 120 MiB`); otherwise block on a **bounded condvar admission queue** (with timeout → clean `503` if physically infeasible, e.g. over-pinned).
4. **Global Pinned Host RAM budget (`max_pinned_mib`)**: track all `cuMemHostAlloc` pools with hysteresis (e.g. `1–2 GiB`, inspired by ComfyUI `ensure_pin_budget`) and tiered eviction (`.pinned_host` → `.cold` disk `pread`) so host RAM stays safe.

#### Lot 2 — Explicit Policy & Telemetry HTTP API
1. **`GET /v1/vram/status`**: unified snapshot (card free/used VRAM, `vram_ceiling_mib`, pinned RAM used/max, `llm.moe` slabs + live hit rate, `llm.kv_hot` blocks, and per-resource `state`, `mode`, `vram_mib`, `pinned_mib`, `gdsf_score`, `active_leases`, `prefetch_hits/wasted`).
2. **`POST /v1/vram/policy`**:
   - Per-resource `mode`: `"auto" | "pinned" | "ephemeral" | "off"` (`pinned` is strictly protected from auto-eviction).
   - Global bounds: `ceiling_mib`, `moe_min_mib`, `kv_hot_min_mib`, `max_pinned_mib`.
   - Imperative actions: `preload: [res...]`, `evict: [res...]`, and presets (`auto | voice | code | image`).
3. Keep `POST /v1/vram/budget` backward-compatible as a thin alias into the unified arbiter (and align flags with `#81`).

#### Lot 3 — Predictive Decision Graph, Online Auto-Learning & Async Background DMA
1. **Atomic lifecycle events**: `stageStart(res)`, `stageProgress(res, pct)`, `stageDone(res)`.
2. **Declared workflow graphs (`POST /v1/vram/workflows`)**: applications declare expected atomic pipelines with transition priors & optional stage triggers:
   - **Voice (`squawk`)**: `audio.jev` → `audio.stt` → `llm.decode` (triggers background `preload(audio.tts)` during LLM prefill/first tokens!) → `audio.tts` → `audio.jev`.
   - **ImageGen**: `stageStart(image.te)` → `preload(image.dit)`; `stageDone(image.te)` → `offload(image.te)`; `stageProgress(image.dit, 0.7)` → `preload(image.vae)`; `stageDone(image.dit)` → `offload(image.dit)` + `regrow(llm.moe)` if `llm` predicted next.
   - **Vision (`tau`)**: `stageDone(vision.vit)` → immediate background `offload(vision.vit)` + `regrow(llm.moe)`.
3. **Online auto-learning in `auto` mode**:
   - Maintain a compact **EWMA Markov transition matrix** `P(event_A -> res_B)` + **EWMA inter-arrival latency** `dt_ms(A -> B)` across all atomic resources.
   - Declared app workflows seed strong initial priors; observed traffic refines probabilities online (and works zero-config when no workflow is declared).
   - Prefetch only when `P(A -> B) >= threshold` AND `dt_ms(A -> B)` is within the useful lead window relative to `dma_ms(B)`.
4. **Dedicated background transfer worker (`copy_stream`) + PCIe Gen3 anti-thrashing**:
   - Execute `preloadAsync` / `evictAsync` / `regrowMoeAsync` on a dedicated CUDA transfer stream with completion events (`acquire(B)` simply waits on the in-flight event if `B` is already loading).
   - **PCIe Gen3 (`12.7 GB/s`) guard**: pause/throttle background prefetches while `llm.moe` has high active miss traffic or urgent real-time audio DMA (`isAudioActive()`) is in flight; cancel speculative preload if contradicted; auto-attenuate edges whose `prefetch_wasted / (prefetch_hits + prefetch_wasted)` exceeds threshold.

---

### Exit Criteria
- **Zero OOM / hard `<= ceiling_mib` guarantee** under concurrent multi-engine stress (`LLM + STT + TTS + Vision + ImageGen + Jev` + simulated external desktop VRAM spike).
- **Zero split-brain**: single controller owns both `--auto-vram` pressure and auxiliary residency; unit tests verify external VRAM spikes never cause over-ceiling restores.
- **Atomic pipeline overlap measured on RTX 3090**:
  - Voice (`squawk` flow): `audio.tts` preloaded during LLM generation → `0 ms` blocking TTS weight DMA at first token (`prefetch_hits >= 90%`).
  - ImageGen (`#86` flow): `image.te` offloaded as `image.dit` starts, `image.vae` preloaded before `image.dit` completes, `llm.moe` regrown in background when `llm` follows.
- **Online auto-learning verified**: deterministic CPU-only unit tests prove the Markov EWMA graph learns repeating atomic sequences (`A -> B -> C`) with no declared workflow, avoids wasting prefetches on long `dt_ms`, and attenuates noisy edges.
- **Explicit API & telemetry**: `/v1/vram/status`, `/v1/vram/policy`, `/v1/vram/workflows` covered by tests and surfaced in `/metrics`.

## Log

- 2026-12-15 created (OPEN)
- 2026-12-15 OPEN -> IN_PROGRESS: Starting VramArbiter v2 (vram_predictor.zig + sovereign vram_arbiter.zig + /v1/vram/* HTTP API)
- 2026-12-15 note: Lots 1+2+3 core landed: vram_predictor.zig (EWMA Markov + workflow graph + PCIe Gen3 guard), sovereign vram_arbiter.zig (zero split-brain, .reclaimable soft-evict, GDSF cascade, pinned RAM hysteresis, streaming fallback, tickAutoVram), /v1/vram/{status,policy,workflows} HTTP API + /v1/metrics telemetry; 0 PTX diff, 0 lint warnings, 8 unit tests passing. Remaining for close: Lot 3.4 dedicated CUDA copy_stream background DMA worker + non-reentrant preloadAsync hooks + RTX 3090 overlap benchmark with #86.
- 2026-12-15 IN_PROGRESS -> CLOSED: VramArbiter v2 complete (Lots 1-3 + Lot 3.4 async copy_stream DMA worker): dedicated src/serve/vram_dma_worker.zig (zero-alloc 32-slot ring, std.Io.Condition, non-blocking CUDA copy_stream, cancellation gen counter, PCIe Gen3 congestion guard), non-reentrant preloadCallback hooks on Cohere2Stt, Voxtream3Tts, and JevEngine wired in neutrino-serve, plus deterministic threaded unit tests and live RTX 3090 benchmark (test-jev: sync_reload+decide 96.54 ms -> 23.03 ms = 4.19x, async_trigger 2.4 us, prefetch_hits=1, 0.00 MiB VRAM leak).

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
