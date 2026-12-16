---
id: 101
title: Research [arXiv:2611.04794] Bevy: runahead concurrent request interleaving for offloaded Elastic MoE
status: CLOSED
priority: low
area: serve
target: research-2026
depends: 22, 26, 88
created: 2026-12-15
---

## Description

**Paper:** *Accelerating Offloading-Based MoE Inference by Interleaving Concurrent Requests* (Bevy) — Hongseung Yu, In Gim, Kyunghan Lee, Lin Zhong (Nov 2026)  
**arXiv:** https://arxiv.org/abs/2611.04794

### Idea
Shows that heuristic expert prefetching can become **counterproductive** once a GPU expert cache retains the predictable hot experts (remaining misses are hard to predict and waste PCIe bandwidth). Instead, **Bevy** exploits **concurrent requests** via **runahead execution**: requests whose experts are resident run ahead to later layers, exposing their *exact* upcoming missing experts early so PCIe fetching overlaps 100% with compute of other ready requests, paired with a self-balancing layer-wise batching scheduler (up to `3.46x` over `llama.cpp` and `1.55x` over prefetching baselines).

### Fit for `neutrino`
- Tailor-made for our multi-client `ContinuousScheduler` (`B = 2..8`, `#26`) + `ElasticExpertPool` (`#22`) + `VramArbiter v2` (`#88`) — especially on multi-branch agentic workloads like `poke-tau` ToT (`B=3..4`) running under partial MoE VRAM!

### Experiment & Exit Criteria
- Benchmark multi-client `B=4` and `B=8` aggregate tok/s at 50% Elastic MoE VRAM (`-8 GiB`) comparing synchronized batching + prefetch vs Bevy-style runahead interleaving.
- Verify bit-exact logits parity per request across all concurrent slots.

## Hardware Roofline Study & Verdict (2026-12-16 — **NO-GO / Deferred** on single-user 24 GiB RTX 3090)

### Benchmark Protocol
Measured live ReleaseSafe `neutrino-serve` (`voice-1m`, Qwen4-35B-A3B `IQ4_XS`, `--no-mtp`, `--vram-ceiling 22000`, `gen=64 tok/req`, SM `1905–1965 MHz`, `36–56 °C`) across 100%/75%/50%/25% Elastic MoE VRAM (`16,640 / 12,480 / 8,320 / 4,160 MiB`), three workloads (`B=1 single`, `B=4 hetero` diverse topics, `B=4 ToT` shared reasoning prefix), and three cache policies (`auto`, `wtinylfu`, `pinned`). Hardware PCIe Gen3 x16 DMA floor = `134.2 µs/expert` (`1.625 MiB @ 12.7 GB/s`).

### Measured Results
| Workload | MoE VRAM | Policy | SM MHz | Hit % | Miss/step | Agg tok/s | ms/step | `T_pcie` floor | `max(HBM, PCIe)` | Gap (`Actual/Ideal`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B=1 single` | 100% (`16640M`) | `auto` | 1935 | 100.00% | 0.00 | **132.1** | **7.57** | 0.00 ms | 7.57 ms | 1.00× |
| `B=1 single` | 75% (`12480M`) | `auto` | 1965 | 89.90% | 32.31 | 67.2 | 14.87 | 4.34 ms | 7.57 ms | 1.97× |
| `B=1 single` | 50% (`8320M`) | `auto` | 1965 | 85.10% | 47.67 | 52.4 | 19.08 | 6.40 ms | 7.57 ms | 2.52× |
| `B=1 single` | 50% (`8320M`) | `wtinylfu` | 1965 | 94.62% | 17.20 | 70.9 | 14.11 | 2.31 ms | 7.57 ms | 1.86× |
| `B=1 single` | 50% (`8320M`) | `pinned` | 1965 | **97.41%** | **8.28** | **80.2** | **12.47** | 1.11 ms | 7.57 ms | 1.65× |
| `B=1 single` | 25% (`4160M`) | `pinned` | 1965 | 74.51% | 81.58 | 39.8 | 25.13 | 10.95 ms | 10.95 ms | 2.30× |
| `B=4 hetero` | 100% (`16640M`) | `auto` | 1920 | 100.00% | 0.03 | **241.6** | **16.56** | 0.00 ms | 16.56 ms | 1.00× |
| `B=4 hetero` | 75% (`12480M`) | `auto` | 1965 | 92.20% | 99.86 | 104.7 | 38.19 | 13.40 ms | 16.56 ms | 2.31× |
| `B=4 hetero` | 50% (`8320M`) | `auto` | 1965 | 79.53% | 262.03 | 60.1 | 66.58 | 35.16 ms | 35.16 ms | 1.89× |
| `B=4 hetero` | 50% (`8320M`) | `wtinylfu` | 1950 | 83.46% | 211.67 | 67.8 | 58.97 | 28.40 ms | 28.40 ms | 2.08× |
| `B=4 hetero` | 50% (`8320M`) | `pinned` | 1950 | **84.50%** | **198.34** | **70.6** | **56.63** | 26.61 ms | 26.61 ms | **2.13×** |
| `B=4 hetero` | 25% (`4160M`) | `pinned` | 1950 | 52.55% | 607.33 | 32.8 | 121.77 | 81.48 ms | 81.48 ms | 1.49× |
| `B=4 ToT` | 100% (`16640M`) | `auto` | 1905 | 100.00% | 0.00 | **236.8** | **16.89** | 0.00 ms | 16.89 ms | 1.00× |
| `B=4 ToT` | 50% (`8320M`) | `auto` | 1935 | 90.44% | 122.33 | 86.9 | 46.04 | 16.41 ms | 16.89 ms | 2.73× |
| `B=4 ToT` | 50% (`8320M`) | `wtinylfu` | 1935 | 95.93% | 52.08 | 111.8 | 35.79 | 6.99 ms | 16.89 ms | 2.12× |
| `B=4 ToT` | 50% (`8320M`) | `pinned` | 1935 | **96.91%** | **39.52** | **121.0** | **33.05** | 5.30 ms | 16.89 ms | **1.96×** |
| `B=4 ToT` | 25% (`4160M`) | `pinned` | 1935 | 66.45% | 429.39 | 45.3 | 88.23 | 57.61 ms | 57.61 ms | 1.53× |

### Analysis & Rationale for Deferring
1. **Real headroom at 50% VRAM `B=4`**: Zero-Copy `LDG.E.128` inside our single-launch 40-layer `phases_graph` pays `202 µs/miss` (`B=4 hetero`), `409 µs/miss` (`B=4 ToT`), and `592 µs/miss` (`B=1` PCIe latency starvation) vs `134 µs/miss` Copy Engine DMA, and serializes HBM with PCIe.
2. **Realistic Bevy ceiling (after `+4.5 ms` shared-weight duplication of `2+2` micro-batching + `~1.5 ms` 40-layer host sync)**:
   - `B=4 hetero @ 50% VRAM`: `56.6 ms -> ~28–30 ms` (`~1.8–1.9×`, `71 -> ~135 tok/s`).
   - `B=4 ToT @ 50% VRAM`: `33.1 ms -> ~22.5 ms` (`~1.47×`, `121 -> ~175 tok/s`).
   - `B=1` and `100%` VRAM steady state: `0%` gain.
3. **Architecture cost vs payoff**: Full Bevy requires dismantling the 1-launch 40-layer `phases_graph` into **80 per-layer sub-graphs + 40 host-GPU router syncs/step + scratch VRAM staging ring + `2+2` micro-batch remapping** — high complexity and regression risk on the 100% VRAM fast path for a regime (`B >= 2` sustained at `<= 50%` MoE VRAM) that rarely occurs on a 24 GiB single-user RTX 3090 where `VramArbiter` holds auxiliary engines at `0 MiB` at rest (`100%` MoE residency >95% of the time).
4. **Actionable side finding (reproducing Bevy's core empirical observation #1)**: On a warmed 50% cache, `auto`/`wtinylfu` unconditional window promotions saturate PCIe and slow decode by **`-8%` to `-35%`** vs `pinned` (`80.2` vs `70.9`/`52.4 tok/s` on `B=1`; `121.0` vs `111.8`/`86.9 tok/s` on `B=4 ToT`). If heavy 50% VRAM serving is ever needed (e.g. a 12–16 GiB GPU or permanent co-resident 10 GiB workload), a cheap promotion-throttle / hit-rate-gated freeze in `elastic_moe.zig` captures `+14–53%` with zero graph surgery; Bevy itself should only be revisited on a 12–16 GiB card or multi-tenant server.

### Follow-up Fix Landed: Dynamic ROI + Hit-Rate `Policy.auto` (2026-12-16)
Extracted `CacheTrackerFor` into `src/serve/elastic_cache_tracker.zig` (`elastic_moe.zig` `1,474 -> 1,151 L`), fixed `Pool.onStepComplete` to only count actually DMA-queued promotions (`planAccess` + `recordPromotion`), and replaced the static `resident_frac >= 0.70` rule in `Policy.auto` with a dynamic 32-token 3-regime controller (`wtinylfu` <-> `decay_lfu` <-> `pinned`) driven by 2-generation in-VRAM reuse ROI (`prom_hits / proms`) and sliding hit rate.

**Measured RTX 3090 paired A/B (`@ 50%` MoE VRAM = `8,320 MiB`, `--no-mtp`, fresh `100% -> 50%` reset per policy, SM `1950–1980 MHz`, `39–62 °C`)**:
- `B=1 sustained` (`192t`): old `auto` (`wtinylfu`) `44.5 tok/s` (`hit 69.3%`, `1536` proms) -> **new `auto` `102.6 tok/s` (`2.31×`, `hit 96.4%`, `449` proms, `wtinylfu->pinned`; vs `pinned` `103.8`)**
- `B=1 domain shift` (Code -> FR prose -> Math, `288t`): old `auto` `47.3 tok/s` (`hit 75.6%`) -> **new `auto` `78.3 tok/s` (`1.66×`, `hit 93.0%`, `wtinylfu->decay_lfu->pinned`; vs `pinned` `81.2`)**
- `B=4 hetero` (`384t`): old `auto` `67.5 tok/s` (`hit 78.8%`) -> **new `auto` `100.0 tok/s` (`1.48×`, `hit 89.6%`, `wtinylfu->pinned`, beating static `pinned` `95.0 tok/s` / `87.9%`!)**
- `B=4 ToT` (`384t`): old `auto` `87.7 tok/s` (`hit 87.3%`) -> **new `auto` `147.6 tok/s` (`1.68×`, `hit 97.1%`, `96` proms, `wtinylfu->pinned`; vs `pinned` `147.9`)**

## Log

- 2026-12-15 created (OPEN)
- 2026-12-16 OPEN -> CLOSED: NO-GO/deferred on 24 GiB single-user RTX 3090: 1.45-1.9x projected ceiling at 50% VRAM B=4 does not justify dismantling 40L phases_graph into 80 sub-graphs + 40 host syncs/step; logged full headroom table & promotion-thrashing finding

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
