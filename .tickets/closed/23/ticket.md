---
id: 23
title: Share idx_k scan across batch rows in qsaIdxScoreGridStride (1M ctx + MTP)
status: CLOSED
priority: medium
area: attention
target: lot6-qsa-1m
created: 2026-12-09
closed: 2026-12-09
---

## Description

In `src/blocks/qwen4/layer.zig`, `qsaIdxScoreGridStride` previously read the full pooled `idx_k` buffer (`33 MB/layer × 10 = 330 MB` at `1M` context) once per batch token (`4 × 330 MB = 1.32 GB` at `r=4` MTP verify).

By staging `qsa_idx_q[0..live]` in SMEM (`<= 8 KiB` for `max_rows <= 4`) and scanning `idx_k` once across all `live` rows in the batch, HBM traffic on `idx_k` drops by up to `4x` at `r=4`.

## Results (commit `a827067`)

- Implemented in `src/blocks/qwen4/layer.zig` (`qsaIdxScoreGridStride`) and benchmarked with `tests/qwen4_kv2tier.zig` (`r = 1..4` from `2k` to `1M`, SM `1935 MHz`).
- **100 % bit-exact**: `pos2111_fp = 0x4cb6a77e3817c356`, `16/16 top-1`, `KL = 8.485e-5`.
- **`1M r=4`**: `25.35 ms -> 23.20 ms` (**`-2.15 ms`**).
- **`512k r=3`**: `19.10 ms -> 17.09 ms` (**`-2.01 ms`**).

## Log

- 2026-12-09 created & closed (`a827067`)
