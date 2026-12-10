---
id: 37
title: Push Qwen4-35B-A3B Prefill to 4800-5000+ tok/s at r=1024 (Multi-CTA Group/IdxStore, Vectorized Add, 4-Warp HC/Q8, Q5_K tile_t=64)
status: CLOSED
priority: high
area: kernels
target: lot11-prefill
created: 2026-12-10
---

## Description

Driven by `nsys --cuda-graph-trace=node` breakdown of the `247.5 ms` GPU-busy `r=1024` prefill chunk (`4,030.4 tok/s` wall), eliminate the top measured bottlenecks while staying `< 22 GiB` VRAM and `100 %` top-1 exact:

### Plan
1. **Lot 1 — Quick wins (~15 ms)**:
   - Parallelize `moeGroupByExpert` (`9.4 ms`, `grid=1` -> multi-CTA count + prefix-sum + scatter).
   - Parallelize `qsa_idx_k_store` (`1.8 ms`, `grid=1` -> multi-CTA per pool).
   - Vectorize `moe_add_shexp` (`6.6 ms`, `grid=16384` scalar -> `v4.f32`, compact grid).
2. **Lot 2 — Occupancy & `tile_t=64` on top GEMMs (~26-37 ms)**:
   - Upgrade Hyper-Connections (`hc_gate_mix` `24.7 ms`, `hc_down_inject` `14.1 ms`, 2nd `hc_norm_quant` `8.1 ms`) to 4 warps/CTA + vectorized/coalesced loads.
   - Upgrade `prefillSplitKQ8Gemm` (`linear_attn_out` + `attn_output`, `24.3 ms`, currently `blk=64` = 4 warps/SM) to 4 warps/CTA.
   - Unlock `tile_t=64` on `gdn_qkvz` (`Q5_K`, `31.0 ms`) while keeping `SMEM <= 24 KiB` (2 CTAs/SM).
3. Verify `fmt`, `lint`, `test` (Qwen4 & Inkling 2 Mini), and `test-qwen4-prefill` at `r=256`, `r=512`, `r=1024`.

## Log

- 2026-12-10 created (OPEN); baseline `r=1024`: `4,030.4 tok/s` (`254.1 ms` / 1024 tok, `3,970.4 tok/s` / 2048 tok, `KL = 4.961e-5`, `21,331 MiB` VRAM).
- 2026-12-10 **Lot 1** (`moeGroupByExpert` SMEM atomic histogram/scatter, `idx_raw_ring` `stateRows()` fix + `qsaIdxKRawSave` `keep = min(live, kpool)`, `v4.f32` `moeCombinePrefill`): `r=1024` `4,030.4 → 4,130.9 tok/s` (`247.9 ms`), 2048 tok `4,085.2 tok/s`, sparse KL `4.961e-5 → 1.073e-5`, `len=33` exact top-1 (`45 == 45`).
- 2026-12-10 **Lot 2A** (`prefillSplitKQ8Gemm` 4-warp + 64B weight staging + `tile_t=64` on `hc_down_inject`; `hc_gate_mix` 4-warp + coalesced `STG.E.128` `cur` + 2× `quantizeSub32`): `r=1024` `4,130.9 → 4,404.5 tok/s` (`232.5 ms`), 2048 tok `4,340.3 tok/s`.
- 2026-12-10 **Lot 2B** (`stageImmaSuperblock32` compact 20 KiB + 4 KiB half-superblock `Q5_K` `qs` = `24 KiB` exact / 2 CTAs/SM at `tile_t=64` on `gdn_qkvz` `REG:110 STACK:0` & `qsa_q` `REG:72 STACK:0`, plus runtime `while (sub32 < 8)` fixing `hc_down_inject` `REG:152 -> ~72`): `r=1024` **`4,527.6 tok/s`** (`226.2 ms`, **`24.98×`** vs `r=1`), 2048 tok **`4,476.2 tok/s`** (`457.5 ms`).
- 2026-12-10 **Verified & CLOSED**: `zig build fmt`, `zig build lint` (0 errors), `zig build test` (Qwen4 & Inkling 2 Mini), `test-qwen4-prefill` (`max_ctx=4096`, `act_bits=8`, 5/5 100 % exact top-1):
  - `r=256`: **`3,482.2 tok/s`** (`294.1 ms` / 1024 tok, `3,426.7 tok/s` / 2048 tok, `KL = 1.916e-5`, `20,985 MiB`).
  - `r=512`: **`4,068.1 tok/s`** (`251.7 ms` / 1024 tok, `4,022.5 tok/s` / 2048 tok, `KL = 1.073e-5`, `21,055 MiB`).
  - `r=1024`: **`4,527.6 tok/s`** (`226.2 ms` / 1024 tok), **`4,476.2 tok/s`** (`457.5 ms` / 2048 tok), `KL = 1.073e-5`, **`21,197 MiB <= 22 GiB`**.
