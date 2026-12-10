---
id: 33
title: Tensor-Core m16n8k16 & Coalesced Q5_K/MoE Prefill Acceleration (Qwen4-35B-A3B)
status: CLOSED
priority: high
area: kernels
target: lot11-prefill
created: 2026-12-10
---

## Description

Accelerate `qwen4_prefill` batched prefill on RTX 3090 (`sm_86`) from the measured baseline:
- `prefill-rows=64`: **1 550.1 tok/s** (`660.6 ms` / 1024 tok, `1 506.5 tok/s` / 2048 tok, `KL = 1.179e-5`)
- `prefill-rows=128`: **1 842.4 tok/s** (`555.8 ms` / 1024 tok, `1 786.4 tok/s` / 2048 tok, `KL = 1.545e-5`)

`nsys --cuda-graph-trace=node` breakdown (`prefill-rows=64`, ~41 ms/chunk):
1. `moePrefillGateUp` (`v1_o21`/`v3_o28`, `IQ4_XS`): **8.88 ms** (22 %) — uses `m8n8k16`, runs full `n_tiles` even when `count <= 8`.
2. `gdn_qkvz` (`v1_o4`, `Q5_K` `12288x2048`): **6.43 ms** (16 %) — non-coalesced 32-bit `LDG.E` weight loads, `header` reloaded 8x/block, `m8n8k16`.
3. `moePrefillDown` (`v1_o22`/`v3_o29`, `Q4_K`): **3.97 ms** (10 %) — `m8n8k16`, runs full `n_tiles` even when `count <= 8`.
4. `prefillSplitKQ8Gemm` (`ssm_out`, `attn_output`, `shexp_down`): **~4.5 ms** (11 %) — `m8n8k16`.

### Plan
1. Introduce `imma16816` (`mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`, 2x M-density, 2x fewer SMEM `LDS` of `smem_q`/`smem_s`/`smem_n`) + coalesced `LDG.E.128` SMEM staging for `Q5_K` in `prefillGemm`.
2. Upgrade `moePrefillGateUp` & `moePrefillDown` with `tile_len` early-skip on unused `nt` tiles and `imma16816` (`M=16`).
3. Upgrade `prefillSplitKQ8Gemm` to `imma16816` (`M=16`).
4. Verify KL parity (`test-qwen4-prefill` at `r=64` and `r=128`) and measure exact tok/s gain.

## Log

- 2026-12-10 created (OPEN); baseline `r=64` 1550.1 tok/s, `r=128` 1842.4 tok/s.
