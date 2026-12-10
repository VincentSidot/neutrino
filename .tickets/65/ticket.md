---
id: 65
title: Accelerate full-1m (kv_host + elastic_vram) Prefill Above 2k Context (480 -> 2,500+ tok/s)
status: OPEN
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
