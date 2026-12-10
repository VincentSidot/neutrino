---
id: 41
title: Multi-Arch GPU Support — Blackwell (sm_120, RTX 5090, FP4/FP8 Tensor Cores)
status: OPEN
priority: low
area: kernels
target: multi-arch
created: 2026-12-10
---

## Description

Add `-Dgpu-arch=sm_120` support for NVIDIA Blackwell GPUs (RTX 5090, 32 GB GDDR7, 1,792 GB/s, native FP4/FP8 Tensor Cores):
- Parameterize `mcpu` (`sm_86` / `sm_89` / `sm_90` / `sm_120`) in `build.zig` and kernel `ptxas` target flags.
- Retune CTA wave sizes for 170 SMs (RTX 5090) vs 82 SMs (RTX 3090).
- Leverage native `mma.sync` FP4 (`e2m1`) / FP8 (`e4m3`) Tensor Core instructions for prefill and multi-row decode (32 GB VRAM also holds Qwen4-35B-A3B + 128k–256k KV + MTP 100 % in VRAM with headroom).

## Log

- 2026-12-10 created (OPEN).
