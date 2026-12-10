---
id: 39
title: Accelerate Live Serve Prefill (HMMA QSA for kv_q4_1/kv_q8_0 + Batched MTP blk.40 Catch-Up)
status: CLOSED
priority: high
area: kernels
target: lot11-prefill
created: 2026-12-10
---

## Description

In `neutrino-serve` (`-Dprefill-rows=1024 -Dkv-q4-1=true -Dmax-ctx=32768` + native MTP `blk.40`), live HTTP prefill is `2,106 tok/s` (`952 ms` for 2,006 tokens) vs `4,577 tok/s` (`452 ms` for 2,048 tokens) in `f16` without MTP catch-up. The gap comes from two remaining bottlenecks:
1. **`qsaFlashDenseTc` (`HMMA.16816.F16`)** currently only runs on `kv_f16` (`!kv_q8 and !kv_q4`), so `kv_q4_1` and `kv_q8_0` fall back to scalar/dp4a `qsaFlashSplit` + `qsaFlashReduce` (and extra `qsa_gate` + `quantizeSub32`).
2. **MTP `blk.40` KV catch-up** during prefill currently runs on `mtp_gpu` at `max_rows = 4` (`~350 ms` for 2,000 tokens, `~170 ms` per 1,024 tokens!), dominating live TTFT.

### Plan
1. Extend `qsaFlashDenseTc` (`HMMA.16816.F16`) to support `kv_q8_0` (dequantize `i8 * scale` directly into `f16x2` SMEM) and `kv_q4_1` (`SealKV`: unpack `q4_1` + sink tokens into `f16x2` SMEM + apply `invRht256` on the HMMA output before fused `qsa_gate` + `quantizeSub32`).
2. Accelerate MTP `blk.40` catch-up (batched `qwen4_mtp_prefill` or higher-row catch-up sharing `mtp_gpu` weights & state with 0 extra weight VRAM) so `+mtp catchup` approaches `~3,800–4,200 tok/s` and live `neutrino-serve` TTFT jumps to `~3,500–4,000 tok/s`.
3. Verify exactness (`KL < 1e-3`, 100 % `top-1`, 100 % lossless MTP greedy tokens), `r=256/512/1024`, live `neutrino-serve` (`<= 22 GiB`), `fmt`, `lint`, `test` (Qwen4 + Inkling 2 Mini).

## Log

- 2026-12-10 created (OPEN); live serve baseline (`r=1024`, `kv_q4_1`, `32k ctx`, MTP): `2,106.4 tok/s` (`952.3 ms` / 2,006 tok, `21,681 MiB` VRAM).
- 2026-12-10 **Part A**: extended `qsaFlashDenseTc` (`HMMA.16816.F16`) to `kv_q8_0` and `kv_q4_1` (`SealKV` + `sealkv.invRht256Warp` fused in epilogue).
- 2026-12-10 **Part B**: added `fillSharedDual` / `initSharedDual`, `qwen4_mtp_prefill` (`r <= 256`, 0 weight/KV duplication), `.q5_k` IMMA.16832 paths in `prefill.zig` (`0` extra SMEM via `stageIndirectImmaSuperblock32`), and wired into `session.zig`, `main.zig`, and `tests/qwen4_prefill.zig`.
- 2026-12-10 **Verified & CLOSED**: `zig build fmt`, `zig build lint` (0 errors), `zig build test` (Qwen4 & Inkling 2 Mini), live `neutrino-serve` (`21,914 MiB <= 22 GiB`, `2,545.8 tok/s` / `788.0 ms` TTFT on 2,006 tok), and `test-qwen4-prefill` (`r=1024`, 5/5 100 % exact top-1):
  - `kv_q4_1`: `1024 tok` **`4,020.9 tok/s`** (`+mtp: 3,727.2 tok/s`, MTP `185.7 → 20.0 ms`, **9.3×**), `2048 tok` **`3,976.4 tok/s`** (`+mtp: 3,688.1 tok/s`, MTP `389.9 → 40.3 ms`, **9.7×**), `KL = 1.190e-5`, `21,364 MiB`.
  - `kv_q8_0`: `1024 tok` **`4,170.5 tok/s`** (`+mtp: 3,820.1 tok/s`), `2048 tok` **`4,086.2 tok/s`** (`+mtp: 3,751.6 tok/s`), `KL = 4.630e-6`, `21,384 MiB`.
