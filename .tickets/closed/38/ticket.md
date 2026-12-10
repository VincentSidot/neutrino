---
id: 38
title: Final Prefill Push Toward 4800-5000 tok/s at r=1024 (hc_gate_mix tile_t=64, Paired Q5_K Nibbles, Float GEMM tile_t=32)
status: CLOSED
priority: high
area: kernels
target: lot11-prefill
created: 2026-12-10
---

## Description

Final measured prefill pass driven by the `#37` `nsys` trace (`218.26 ms` GPU busy = `4,692 tok/s` GPU / `4,527.6 tok/s` wall at `r=1024`):
1. `hc_gate_mix` (`20.0 ms`, 80 calls): bump `tile_t = 64` for `prefill_rows >= 512` (`24 KiB` SMEM exact = 2 CTAs/SM, 2× fewer `Q6_K` weight loads & unpacks, 100 % 128-thread `quantizeSub32` epilogue).
2. `gdn_qkvz` (`Q5_K`, `29.1 ms`, 30 calls): pair `is_hi = 0..1` per `loc_pair` in `prefillGemm` (load `qs_smem_u32` nibbles once per pair instead of twice, zero runtime `is_hi` branch).
3. `prefillFloatGemm` (`ffn_moe_logits` `7.8 ms` + `qsa_idx_q` `2.0 ms`): bump `tile_t = 32` for `out_rows >= 256` at `prefill_rows >= 256` (`16–24 KiB` SMEM, 2× fewer weight reloads).

## Log

- 2026-12-10 created (OPEN); baseline `r=1024`: `4,527.6 tok/s` (`226.2 ms` / 1024 tok, `4,476.2 tok/s` / 2048 tok, `KL = 1.073e-5`, `21,197 MiB` VRAM).
- 2026-12-10 Tried `hc_gate_mix tile_t=64` -> `REG: 197` (halved occupancy -> only `4,546.6 tok/s`); reverted `hc_gate_mix` to `tile_t=32` (`REG: 95`, 4 CTAs/SM) and bumped `shexpPrefillGateUp` to `tile_t=64` (`20 KiB` SMEM, runtime `while (sub32 < 8)`), keeping paired `Q5_K` nibbles (`REG: 118, STACK: 0`) and `prefillFloatGemm tile_t=32` (`REG: 56–62, STACK: 0`).
- 2026-12-10 **Verified & CLOSED**: `zig build fmt`, `zig build lint` (0 errors), `zig build test` (Qwen4 & Inkling 2 Mini), `test-qwen4-prefill` (`max_ctx=4096`, `act_bits=8`, 5/5 100 % exact top-1):
  - `r=1024`: **`4,577.3 tok/s`** (`223.7 ms` / 1024 tok, **`25.25×`** vs `r=1`), **`4,529.6 tok/s`** (`452.1 ms` / 2048 tok), `KL = 1.073e-5`, `21,197 MiB`.
  - `r=512`: **`4,069.6 tok/s`** (`251.6 ms` / 1024 tok), `4,024.2 tok/s` / 2048 tok, `KL = 1.073e-5`, `21,055 MiB`.
  - `r=256`: **`3,438.0 tok/s`** (`297.8 ms` / 1024 tok), `3,387.7 tok/s` / 2048 tok, `KL = 1.916e-5`, `20,985 MiB`.
