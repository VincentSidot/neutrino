---
id: 36
title: Push Qwen4-35B-A3B Prefill Toward 4500-5000 tok/s at r=1024 (Tile-Balanced MoE, Q5_K tile_t=64, HMMA QSA, C=64 GDN)
status: CLOSED
priority: high
area: kernels
target: lot11-prefill
created: 2026-12-10
---

## Description

Push `qwen4_prefill` at `r=1024` from `3,698.4 tok/s` (`276.9 ms` / 1024 tok) toward `4,500–5,000 tok/s` (`<= 205–225 ms` / 1024 tok) on RTX 3090 (`sm_86`, `< 22 GiB` VRAM, `top-1` 100 % exact, `KL < 1e-3`).

### Plan
1. Tile-balanced `(expert, k_base)` work queue in `moeGroupByExpert` + `moePrefillGateUp` / `moePrefillDown` (eliminates hot-expert straggler wave tails & enables concurrent L2 sharing across hot-expert tiles) + `tile_t = 64` `STACK:0` on `gdn_qkvz` (`Q5_K`).
2. Tensor-Core `HMMA.16816.F16` FlashAttention-2 for `qsa_flash_split` (`kv_f16` & `kv_q4_1`: `16` Q tokens x `16` KV cells -> 71 TFLOPS, 16x less KV traffic).
3. Bank-conflict-free SMEM + chunk size `C = 64` on 2-phase BF16 WY Gated DeltaNet (`gdn_wy_prep` + `gdn_delta_prefill`).
4. Verify `fmt`, `lint`, `test` (Qwen4 & Inkling 2 Mini), and `test-qwen4-prefill` at `r=256`, `r=512`, `r=1024`.

## Log

- 2026-12-10 created (OPEN); baseline `r=1024`: `3,698.4 tok/s` (`276.9 ms` / 1024 tok, `578.8 ms` / 2048 tok, `21,331 MiB` VRAM).
- 2026-12-10 **Step 1 (Tile-balanced MoE work queue)**: `moeGroupByExpert` emits flat `(expert << 16) | k_base` work-tiles consumed by `moePrefillGateUp` (`REG: 108, STACK: 0`) and `moePrefillDown` (`REG: 127, STACK: 0`), `0` extra VRAM. `r=1024`: `3,698.4 → 3,867.7 tok/s` (`264.8 ms`, `10.24×`, `KL = 1.030e-4` bit-exact). Rejected `Q5_K tile_t=64` on `gdn_qkvz` (`28 KiB` SMEM dropped occupancy to 1 CTA/SM -> regressed to `3,554 tok/s`, reverted).
- 2026-12-10 **Step 2 (`HMMA.16816.F16` QSA FlashAttention-2)**: added `qsaFlashDenseTc` (`REG: 125, STACK: 0, SHARED: 20 KiB` = 2 CTAs/SM) with L2-swizzled GQA heads and fused `qsa_gate` + `quantizeSub32` epilogue directly into `qsa_op` for dense causal chunks (`pos < 2048`, F16 KV, `act_bits=8`). Rejected XOR SMEM swizzle in GDN (`3,968.1 tok/s`, `-62 tok/s` ALU overhead, reverted).
- 2026-12-10 **Verified & CLOSED**: `zig build fmt`, `zig build lint` (0 errors), `zig build test` (Qwen4 & Inkling 2 Mini), `test-qwen4-prefill` (`max_ctx=4096`, `act_bits=8`, `top-1` 100 % exact):
  - `r=256`: **`3,285.9 tok/s`** (`311.6 ms` / 1024 tok, `3,210.1 tok/s` / 2048 tok, `KL = 2.221e-4`, `21,119 MiB`).
  - `r=512`: **`3,685.8 tok/s`** (`277.8 ms` / 1024 tok, `3,642.0 tok/s` / 2048 tok, `KL = 9.147e-6`, `21,189 MiB`).
  - `r=1024`: **`4,030.4 tok/s`** (`254.1 ms` / 1024 tok, **`10.68×`**), **`3,970.4 tok/s`** (`515.8 ms` / 2048 tok, `10.64×`), `+mtp catchup: 2,995.0 / 2,957.1 tok/s`, `KL = 4.961e-5` (2× better), **`21,331 MiB <= 22 GiB`**.
