---
id: 25
title: Multi-Row B=1..8 Batched Decode Optimization (MoE Dedup, Shared idx_k, Mixed-Client CUDA Graphs)
status: OPEN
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

## Attachments
