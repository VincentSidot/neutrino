---
id: 190
title: VRAM arbiter: stale card_used_mib after unload (missing cuCtxSetCurrent) and phantom vision.vit slot
status: CLOSED
priority: medium
area: serve
target: 
created: 2026-12-29
---

## Description

Observed on the live Unified AI Daemon (`127.0.0.1:13703`, RTX 3090, `driver 620.85.02`, `2026-12-29`) after `qwen4-35b-a3b` auto-unloaded via `idle_unload_s = 900s` (`active_model: null`):

- `GET /v1/metrics` reported the real card usage: `vram_used_mib: 2063 / 24122` (`nvidia-smi`: `2058 MiB` card used, `350 MiB` for `neutrino-serve`).
- `GET /v1/vram/status` reported stale values from before the unload:
  - `"card_used_mib": 21655`, `"other_vram_mib": 21655` (off by ~19.6 GiB!).
  - `"vision.vit"`: `"registered": true, "state": "pinned_host", "pinned_mib": 454` (inflating `"total_pinned_mib": 2119` by `454 MiB` even though `qwen4-35b-a3b` and its `VisionEncoder` were already destroyed).

### Root causes (checked in code)

1. **Stale `card_used_mib` / missing `cuCtxSetCurrent` on `defaultCudaMemInfoHook()`**
   - `VramArbiter.defaultCudaMemInfoHook()` (`src/serve/vram_arbiter.zig:283-295`) calls bare `cuda.memInfo()` without binding a CUDA context on the calling thread.
   - `ModelManagerBackend.init()` (`src/serve/model_manager.zig:215`), `ensureCudaContext()` (`model_manager.zig:586`), `unloadModelLockedLifecycle()` (`model_manager.zig:560`), and `SingleSlotBase.detachArbiterHooks()` (`src/serve/backend_drivers.zig:304`) all install `defaultCudaMemInfoHook()`.
   - When unloaded, `ModelManagerBackend.vramStatusImpl()` (`model_manager.zig:894-901`) runs directly on the HTTP worker thread (no CUDA context current), so `cuda.memInfo()` fails (`CUDA_ERROR_INVALID_CONTEXT` -> `null`), and `statusSnapshotAt()` silently falls back to the stale cached `self.last_card_used_mib` (`21655`).
   - By contrast, `ModelManagerBackend.sampleVramMib()` (`model_manager.zig:774-781`, used by `/v1/metrics`) and `SingleSlotBase.queryCardMemHook()` (`backend_drivers.zig:454-462`, used while NemoChonk/Glimmer is active) both call `ctx.setCurrent()` before `cuda.memInfo()`.
   - **Secondary impact**: `VramArbiter.maxAvailableBytes()` (`vram_arbiter.zig:927-943`, used by `GET /v1/capabilities` `max_pixels_now` and image-gen pre-flight `507 vram_too_small` checks) also calls `queryCardMemLocked()` on HTTP threads; when unloaded, a failing `defaultCudaMemInfoHook()` makes it fall back to the full `vram_ceiling_mib` instead of `vram_ceiling_mib - card_used_mib`.

2. **Phantom `vision.vit` slot survives LLM unload / hot-swap**
   - `scheduler_init.zig:298-303` (Qwen4) registers `.vision` on `ext_arbiter` with `.initial_state = .pinned_host, .pinned_bytes = enc.weights_bytes` (`454 MiB`), and `nemochonk_backend.zig:222` / `glimmer_backend.zig:163` call `base.registerEphemeralVision(...)` on `ext_arbiter`.
   - On unload, `scheduler_init.deinit()` (`scheduler_init.zig:411-413`), `SingleSlotBase.detachArbiterHooks()` (`backend_drivers.zig:297-306`), and `ModelManagerBackend.unloadModelLockedLifecycle()` (`model_manager.zig:555-558`) detach `elastic` / `kv_elastic` / `llm_footprint`, but never call `arb.unregister(.vision)` (nor emit a transition event to `.cold` if appropriate).
   - Result: `vision.vit` stays `registered: true` (and `pinned_host` `454 MiB` after Qwen4) even when `active_model == null` or after hot-swapping to a text-only preset.

3. **Verify idle daemon VRAM delta (`350 MiB` vs `+263 MiB` boot baseline)**
   - In `daemon.zon` with GPU auxiliaries enabled (`persistent_cuda = true`), `nvidia-smi` showed `350 MiB` for `neutrino-serve` while completely idle after 2 Qwen4 load/unload cycles and 31 `image.dit` reloads (`docs/STATE.md` documents `+263 MiB` at fresh unloaded boot).
   - Check whether the `~+87 MiB` difference is purely CUDA driver internal context high-water mark or if any persistent auxiliary resource contributes unnecessarily — in particular, `main.zig:100-200` + `src/image_gen/pipeline.zig:313-315` calls `root.KernelFns.load(kernel_image)` once per configured entry in `.image_models` (3 separate `cuModule` loads for the same image-gen kernel image).

### Scope
- Make the daemon-level `MemInfoHook` context-aware (call `ctx.setCurrent()` before `cuda.memInfo()`, matching `SingleSlotBase.queryCardMemHook` and `ModelManagerBackend.sampleVramMib`), and refresh `last_card_used_mib` on unload so `GET /v1/vram/status` and `maxAvailableBytes()` are always live on HTTP threads regardless of load state.
- Unregister / clear the `.vision` slot on LLM unload/detach across Qwen4 (`scheduler_init.deinit`), NemoChonk/Glimmer (`SingleSlotBase.detachArbiterHooks`), and `ModelManagerBackend.unloadModelLockedLifecycle` (and emit the corresponding `EventRing` transition if `vision.vit` was non-`.cold`).
- Audit & verify idle `neutrino-serve` VRAM across boot -> LLM load/unload -> image-gen cycles (and check whether deduplicating `image_gen` `KernelFns` across `.image_models` meaningfully lowers the persistent CUDA footprint).

### Exit criteria
- After unloading any LLM (`qwen4`, `nemochonk`, `glimmer`), `GET /v1/vram/status` reports `card_used_mib` matching `GET /v1/metrics` (`vram_used_mib`) and `nvidia-smi` immediately (not the pre-unload figure), and `other_vram_mib` matches actual non-accounted card VRAM.
- After unloading a vision-capable LLM, `vision.vit` reports `registered: false, state: "cold", vram_mib: 0, pinned_mib: 0` and `total_pinned_mib` drops accordingly.
- `maxAvailableBytes()` on an HTTP thread while unloaded sees live `card_used_mib` instead of falling back to `vram_ceiling_mib`.
- Unit tests cover `.vision` cleanup on detach/unload and context-aware `MemInfoHook` refresh; live RTX 3090 verification confirms no stale VRAM/pinned numbers and documents the idle `neutrino-serve` VRAM audit.

## Log

- 2026-12-29 created (OPEN)
- 2026-12-29 note: Fixed context-aware daemon `MemInfoHook` (`cudaContextMemInfoHook` / `daemonMemInfoHook` calling `ctx.setCurrent()` before `cuda.memInfo()`), refreshed `last_card_used_mib` on unload so `GET /v1/vram/status` and `maxAvailableBytes()` are always live on HTTP threads, unregistered `.vision` (`vision.vit`) on unload/detach across Qwen4 (`scheduler_init.deinit`), NemoChonk/Glimmer (`SingleSlotBase.detachArbiterHooks`), and `ModelManagerBackend` (emitting `EventRing` transition to `.cold`), and deduplicated `image_gen.KernelFns` across `.image_models` via shared `cuModule` handle. Also fixed `scheduler.zig` `bindArbiterElastic` to avoid installing context-less `defaultCudaMemInfoHook` under an external daemon arbiter. Verified live on RTX 3090: fresh unloaded boot `neutrino-serve=256 MiB` (`+259 MiB` card delta vs `+263 MiB` baseline; `card_used=1946 MiB` matches `/v1/metrics=1946 MiB` and `nvidia-smi=1947 MiB`), Qwen4 load (`19440 MiB`, `vision.vit=pinned_host 454 MiB`) -> unload (`card_used=1954 MiB`, `other=1954 MiB`, `metrics=1954 MiB`, `nvidia-smi=1955 MiB`, `vision.vit: registered=false, state=cold, vram=0, pinned=0`, `total_pinned` returned to exact `1665 MiB` boot baseline, `EventRing` emitted `pinned_host->cold cause=unload`); post image-gen idle `neutrino-serve=262 MiB` (`+0 MiB` after image gen).
- 2026-12-29 OPEN -> CLOSED

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
