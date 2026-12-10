---
id: 25
title: Multi-Row B=1..8 Batched Decode Optimization (MoE Dedup, Shared idx_k, Mixed-Client CUDA Graphs)
status: CLOSED
priority: high
area: performance
target: lot8-multiclient
created: 2026-12-09
---

## Description

Tune `main_gpu` (`src/blocks/qwen4/layer.zig`) for `-Dmax-rows=8` mixed-client decode (`B = 1..8` concurrent sequences) while preserving zero regression on solo `B = 1` MTP (`250–343 tok/s` @ 32k, `235–309 tok/s` @ 1M).

### Work items
1. **Pre-captured CUDA Graphs for `B = 1..8`**:
   - Ensure all `B = 1..8` batch sizes execute as zero-overhead CUDA Graphs (`phases_graph`) with dynamic `row_pos` / `row_slot` / `page_table` updated asynchronously via `writeRowsAsync`.
2. **MoE expert deduplication & GEMV scaling at `B = 4..8`**:
   - Extend `moe_topk` + sorted expert dedup cleanly to `8 × 8 = 64` `(row, pick)` pairs (`<= 64` unique experts per layer).
   - Profile `moeAndShexpGateUp`, `moeAndShexpDown`, `hc_down`, `hc_gate_mix`, `gdn_proj`, `qsa_qkv`, and `output.weight` at `B = 4` and `B = 8` with `nsys` + `cuobjdump` (`STACK: 0`, optimal SMEM staging and occupancy).
3. **Shared-prefix `idx_k` scan in `qsaIdxScoreGridStride` (1M multi-client)**:
   - When multiple active clients share physical prefix pages (`page_table[s1][p] == page_table[s2][p]`), scan shared `idx_k` pools once across those rows (extending `#23`) while scanning divergent suffix pools per client.

### Performance targets (RTX 3090, `<= 22 GiB` VRAM)
- `B = 1` solo MTP: **`0 %` regression** (`250–343 tok/s` @ 32k, `235–309 tok/s` @ 1M).
- `B = 4` concurrent clients: **`280–340 tok/s` aggregate** (`~70–85 tok/s/client`).
- `B = 8` concurrent clients: **`420–550+ tok/s` aggregate** (`~55–70 tok/s/client`).

### Exit criteria
- `nsys` profile and before/after benchmark table recorded in `docs/STATE.md` and `docs/models/qwen4-35b-a3b.md`.
- 100% bit-exact outputs across `B = 1..8` vs isolated single-client runs.

## Log

- 2026-12-09 created (OPEN)
- 2026-12-10 implemented, profiled with `nsys`, and verified on RTX 3090 (CLOSED):
  - Extended all multi-row kernels (`prim.gemv`, `prim.gemvSet`, `prim.floatGemvShared`, `quant.float.rowPartsWide*`, `quant.iq4.rowPartsXs*`, `hc_down`, `hc_gate_mix`, `splitK2Q8Gemv`, `gdnDeltaUpdateSq`, `ffn_moe_router` 2-warp 64-expert dedup, `ffn_moe_shexp_gate_up`, `ffn_moe_shexp_down`) to `-Dmax-rows=8` (`B = 1..8` CUDA graphs).
  - Eliminated `ffn_moe_shexp_gate_up` `STACK: 64` spills via direct `.run` reducing only active `row_mask` bits (`5.55 → 4.10 ms`); switched `prim.gemv`/`prim.gemvSet` to `8`-warp CTAs at `max_rows > 4` (`+50 %` SM occupancy); L2-direct SMEM-free `ffn_moe_shexp_down` (`SHARED: 800 B, STACK: 0`); added CoW-shared physical-pool `idx_k` dedup scan in `qsaIdxScoreGridStride` (`STACK: 32 → 0`).
  - Verified on RTX 3090 (`1950 MHz`, `32/32` 100 % bit-exact): `32k` in-VRAM `B=4` **`316.0 tok/s`** (`12.66 ms`), `B=8` **`429.0 tok/s`** (`18.65 ms`, `21,009 MiB`); `1M` pooled ctx `B=4` **`305.1 tok/s`** (`13.11 ms`), `B=8` **`415.4 tok/s`** (`19.26 ms`, `+11.3 %` vs `373.3`, `21,231 MiB`); `0 %` regression on solo `B=1` MTP (`test-qwen4-mtp` `170.5 tok/s` `r=1`, `258.3 tok/s` `dyn m>=1.5`, `draft 282.6 µs`).

## Attachments
