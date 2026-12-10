---
id: 34
title: Push Qwen4-35B-A3B Prefill Past 3000-4000 tok/s (BF16/TF32 TC, IMMA.16832, Chunk-Parallel GDN)
status: CLOSED
priority: high
area: kernels
target: lot11-prefill
created: 2026-12-10
---

## Description

Push `qwen4_prefill` (`prefill-rows=256`) from `2 148.1 tok/s` (`119 ms` / 256-tok chunk, `476.7 ms` / 1024 tok) toward `3 500–4 000+ tok/s` on RTX 3090 (`sm_86`, HBM ceiling `19.9 ms` = `12 800 tok/s`).

`nsys --cuda-graph-trace=node` breakdown at `r=256` (`119 ms` / chunk):
- `moePrefillGateUp` (`IQ4_XS`): `18.0 ms` (15.1 %)
- `gdn_qkvz` (`Q5_K`): `13.3 ms` (11.2 %)
- `ssm_out` + `attn_output` (`Q8_0`): `12.0 ms` (10.1 %)
- `moePrefillDown` (`Q4_K`): `11.6 ms` (9.7 %)
- `gdn_delta_prefill` (sequential 256-tok): `10.1 ms` (8.5 %)
- `hc_mix`: `9.7 ms` (8.1 %)
- `prefillFloatGemm` (`ffn_moe_logits` `4.2 ms` + `ple_key`/`ple_value` `3.6 ms` + `qsa_idx_q_raw` `1.8 ms`): `9.6 ms` (8.1 %)
- `qsa_q` (`Q8_0`): `4.9 ms` (4.1 %)

### Plan
1. Upgrade `prefillFloatGemm` to `sm_86` Tensor Cores: `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (for `.bf16`) and `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (for `.f32`).
2. Upgrade quantised prefill GEMMs (`prefillGemm`, `prefillSplitKQ8Gemm`, `moePrefillGateUp`, `moePrefillDown`) to `Q8_32` activations + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (4x Tensor Core throughput, 2x fewer scale/sum ops).
3. Implement chunk-parallel Gated DeltaNet (`WY` representation on Tensor Cores) to eliminate the 256-step sequential `warpSum` loop.

## Log

- 2026-12-10 created (OPEN); baseline `r=256`: `2 148.1 tok/s` (`476.7 ms` / 1024 tok, `983.2 ms` / 2048 tok).
- 2026-12-10 closed (CLOSED):
  - `prefillFloatGemm` -> coalesced `LDG.E.128` `BF16` (`m16n8k16`) & `TF32` (`m16n8k8`) Tensor Cores + L2 CTA swizzle + `tile_t=16` (`ffn_moe_logits`: `5.93 → 3.56 ms`).
  - All quantised prefill GEMMs (`prefillGemm`, `prefillSplitKQ8Gemm`, `hc_gate_mix`, `shexpPrefillGateUp`, `moePrefillGateUp`, `moePrefillDown`) -> `quantizeSub32` + `IMMA.16832` (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) + L2-persistent CTA swizzle + `tile_len > nt * 8` early-skip.
  - Gate/Up Warp Split (`per_cta=4`, warps `0..1` gate / `2..3` up) + `tile_t=32` at `r=256` on `moePrefillGateUp` & `moePrefillDown` (`STACK: 24 → 0`, `moe_gate_up`: `22.55 → 15.86 ms`).
  - 2-Phase Chunk-Parallel WY Gated DeltaNet (`C=32`) on `BF16` Tensor Cores (`gdn_wy_prep` `28.5 us` + `gdn_delta_prefill` `138.1 us`, `22.5 KiB` SMEM = 2 CTAs/SM, FP32 state, `+1 MiB` scratch: `10.1 → 5.00 ms`, `2.02x`).
  - L2-persistent CTA swizzle on `qsa_flash_split` (`(kv_head, split)` outer, `token` inner).
  - Verified on RTX 3090 (`test-qwen4-prefill`, all `top-1` 100 % exact, `STACK: 0`, `fmt`/`lint`/`test` + `inkling2_mini` green):
    - `r=64`: `1,615.7 tok/s` (`633.8 ms` / 1024 tok, `4.29x`, `KL=1.178e-5`, `21,093 MiB`).
    - `r=128`: `2,373.2 tok/s` (`431.5 ms` / 1024 tok, `6.32x`, `+21.4 %`, `KL=8.511e-6`, `21,139 MiB`).
    - `r=256`: **`3,057.4 tok/s`** (`334.9 ms` / 1024 tok, `84.0 ms` / 256 tok, `695.7 ms` / 2048 tok, **`8.14x`**, **`+42.3 %`**, `KL=3.577e-4`, `21,229 MiB`).
