---
id: 29
title: Proactive VRAM Auto-Guard (--auto-vram) & Deterministic CLI Wrapper (neutrino-vram)
status: CLOSED
priority: medium
area: serve
target: lot9-elastic
depends_on: [22]
created: 2026-12-10
closed: 2026-12-10
---

## Description

Build the two practical Linux/NVIDIA VRAM-sharing UX layers on top of `#22` (`POST /v1/vram/budget` & elastic MoE slabs) so `neutrino-serve` coexists seamlessly with other GPU workloads (Whisper, TTS, Flux/SD, Blender) without OOMs or manual tuning.

### Work items
1. **Proactive Auto-Guard (`--auto-vram` in `neutrino-serve`)**:
   - Background monitor polling `cuda.memInfo()` (and optional NVML process count) every `100–250 ms`.
   - When total card VRAM crosses a configurable high-water mark (default `21.5 GiB` / `< 2 GiB` free headroom), automatically shrinks elastic MoE slabs in `1–2 GiB` steps (`~10–15 ms` each) via `ContinuousScheduler`.
   - Once card VRAM stays below the low-water mark (e.g. `< 18 GiB`) for a configurable cooldown (e.g. `10 s`), progressively re-expands slabs in the background (`copy_stream`) back to 100 % resident speed.
   - Surface current elastic VRAM budget, resident expert %, hit rate, and active cache policy (`auto` / `wtinylfu` / `decay_lfu` / `lru`) in `GET /health` and the Web UI header.
2. **Deterministic CLI wrapper (`tools/neutrino-vram`)**:
   - Lightweight wrapper (`neutrino-vram <free_size> <cmd...>`, e.g. `neutrino-vram 12G flux ...`) that:
     1. Calls `POST /v1/vram/budget` to free `<free_size>` in `< 60 ms` before the child command starts (preventing OOM on large single-shot `cuMemAlloc` calls).
     2. Runs `<cmd...>`, forwarding exit code and signals.
     3. Restores the previous VRAM budget on `trap EXIT` so `neutrino-serve` re-hydrates automatically in the background.

### Exit criteria
- Launching a sidecar CUDA allocation (`4–8 GiB`) while `neutrino-serve --auto-vram` is actively streaming triggers automatic shrink without OOM or dropped SSE tokens, and restores 100 % resident speed after the sidecar exits.
- `tools/neutrino-vram 8G <cmd>` deterministically frees `8 GiB` in `< 100 ms` before `<cmd>` starts and restores the budget cleanly on exit (including `Ctrl-C`).

## Log

- 2026-12-10 created (OPEN, depends on #22)
- 2026-12-10 closed (CLOSED): Implemented `--auto-vram` proactive Auto-Guard (200 ms watchdog + GPU-thread shrink/grow), `--vram-budget`/`--vram-policy`, live `/health` elastic telemetry, interactive Web UI VRAM slider + presets (`src/serve/ui.html`), `LayerConfig.elastic_vram` for MTP coexistence, and deterministic CLI wrapper `tools/neutrino-vram`. Live-verified on RTX 3090: `neutrino-vram 8G` freed `8 GiB` in `77.6 ms` + 6 GiB sidecar CUDA alloc OK + restored in `33.9 ms`; `--auto-vram` shrank `87.5% -> 74.4%` in `26.6 ms` on external 2.5 GiB CUDA allocation.
