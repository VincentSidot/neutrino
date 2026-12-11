---
id: 65
title: Accelerate full-1m (kv_host + elastic_vram) Prefill Above 2k Context (480 -> 2,500+ tok/s)
status: CLOSED
priority: high
area: prefill
target: lot12-serve
created: 2026-12-10
---

# Accelerate `full-1m` (`kv_host=true`, `elastic_vram=true`) Prefill

## Live Observation (2026-12-10, RTX 3090, `pi code` 16-turn session up to 48.8k ctx)
From `GET /v1/metrics` on `-Dprofile=full-1m` (`max_slots=8`, `prefill_rows=1024`, `kv_q4_1=true`, `kv_host=true`, `kv_hot_blocks=2048`, `max_ctx=1048576`, `elastic_vram=true`):
- At `75.0 %` MoE resident (`12,480 MiB`): `avg_prefill_tps = 386.8 tok/s` (`p50 TTFT = 4.36 s`).
- At `89.4 %` MoE resident (`14,872 MiB`): `avg_prefill_tps = 482.1 tok/s` (`p50 TTFT = 2.95 s`, peaks `592.7 tok/s`), vs `~3,727–4,020 tok/s` in VRAM-only `kv_q4_1` prefill.
- Notably, turn #1 (`pos = 0..9,992`, `cached = 0`) ran at `372.9 tok/s` (`26.8 s`), and turn #16 (`pos = 29,120..39,137`, `10,017` new tokens) ran at `470.5 tok/s` (`21.3 s`).

## Hypotheses to Measure First
1. **PCIe MoE tail during dense `r=1024` prefill**: Even at 90–95 % MoE residency, a 1024-token chunk activates almost all 256 experts/layer; the ~5–10 % host-resident experts are read across PCIe with uncoalesced/repeated tile loads in `moePrefillGateUp` / `moePrefillDown`.
2. **PCIe KV + `idx_k` traffic in `kv_host=true` above `pos = 2048`**: `qsaFlashSplit` reads 512 selected KV cells per token (`1024 × 512` per layer × 10 QSA layers) and `qsaIdxScorePrefill` scans host `idx_k` across PCIe; the 2048-block hot LRU (`8192` tokens) thrashes on 1024-token prefill chunks at 30k–49k context.
3. **`qsa_idx_scores` 1 GiB VRAM footprint (`1024 × 262,144 × 4 B`)**: Consumes 1,024 MiB of VRAM in `qwen4_prefill` at `max_ctx=1M`, directly displacing ~10 slabs (~6.2 %) of MoE experts out of VRAM.

## Plan
1. Capture an `nsys` per-kernel breakdown of a `full-1m` prefill (`r=1024` at `pos=0` and `pos=32768`, both at `95 %` and `100 %` MoE residency) using `tools/bench.py trace`.
2. Shrink `qsa_idx_scores` in `qwen4_prefill` by tiling indexer score + top-512 selection in sub-batches (e.g. `64` or `128` rows at a time → `64–128 MiB` instead of `1,024 MiB`, freeing **~900 MiB VRAM** for MoE experts!).
3. Optimize the top measured PCIe bottleneck(s) from step 1 (e.g., tile-shared host KV staging / deduplicated selected-cell fetches in `qsaFlashSplit`, or batched host-to-SMEM/staging copy for host-resident MoE experts in `moePrefill`).

## Exit Criteria
- `full-1m` prefill throughput increases from **~480 tok/s → ≥ 2,000–2,500+ tok/s** at 32k–48k context under `<= 22 GiB` card VRAM.
- `qwen4_prefill` register VRAM at `max_ctx=1M, r=1024` drops by **~900 MiB** (allowing ~97–100 % MoE residency under `22 GiB`).
- Exact numerical verification (`KL` / top-1) and all unit tests remain green.

## Log
- 2026-12-10 created (OPEN)
- 2026-12-11 closed (CLOSED):
  - Ablated `full-1m` prefill across `75.0 / 87.5 / 93.8 %` MoE residency: isolated `qsaFlashSplit` redundant `kv_host` PCIe traffic (`13.42 GB/chunk` = `~1,180 ms/chunk` = `~74 %` of prefill time) plus `1,024 MiB` `qsa_idx_scores` displacing `~10` MoE slabs.
  - Added generic `Register.max_rows_cap` (`src/model/desc.zig`, `budget.zig`, `runtime/layout.zig`), tiled `qsa_idx_scores` to `64` rows (`qsaIdxScorePrefillSlice` + `qsaIdxSelectRadixSlice`, freeing `~960 MiB` VRAM and keeping scores L2-resident), and added lock-free deduplicated per-layer VRAM KV staging (`qsaStageReset` / `qsaStageCollect` / `qsaStageCopy`, `40 MiB` = `16,384` unique 4-token pools = `65,536` tokens) for sparse `kv_host=true` `qsaFlashSplit`.
  - Measured on RTX 3090 (`-Dprofile=full-1m`, SM `1950 MHz`, `55–64 °C`):
    - `prefill_regs`: `1,227 -> 308 MiB` (**`-919 MiB` VRAM freed**; **100.0 % MoE = `16,640 MiB`** now fits at `22,077 MiB = 21.56 GiB <= 22 GiB`!).
    - `10k` cold prefill (`10,593` tok): **`2,630.0 tok/s`** (`TTFT = 4.03 s`, **~5.5×** vs ~480 tok/s).
    - `32k` sparse prefill (`33,393` tok, `22,833` new sparse tok): **`2,714.1 tok/s`** (`TTFT = 8.41 s`, **~5.6×**).
    - Even at lower MoE budgets (`75 / 87.5 / 93.8 / 96.9 %`), `6–10k` sparse prefill jumped `505 -> 1,074` (`2.13×`), `594 -> 1,574` (`2.65×`), `645 -> 2,053` (`3.18×`), and `2,370 tok/s`.
  - Numerical validation (`test-qwen4-prefill` with `kv_host=true, kv_q4_1=true, max_ctx=1M, prefill_rows=1024`): **5/5 top-1 exact**, `2112 tok sparse KL = 2.723e-5` (`ref_top1 = 279 == bat_top1 = 279`). All CPU unit tests + `inkling2_mini` + `lint` green.
