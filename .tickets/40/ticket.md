---
id: 40
title: Multi-Arch GPU Support — Pascal (sm_61, GTX 1070 / 1080 Ti)
status: OPEN
priority: low
area: kernels
target: multi-arch
created: 2026-12-10
---

## Description

Add `-Dgpu-arch=sm_61` support for NVIDIA Pascal GPUs (e.g. GTX 1070 8 GB, GTX 1080 Ti 11 GB):
- Pascal has `dp4a.s32.s32` (fast INT8 dot products for decode GEMVs) and `sm_61` PTX, but **no Tensor Cores (`mma.sync` / `IMMA` / `HMMA`)** and no `bf16` hardware.
- Gate `IMMA`/`HMMA` prefill paths behind `comptime arch >= 80` (falling back to `dp4a` / FP32 tiled GEMM on `sm_61`) and replace `bf16` intrinsics with `f16`/`f32` equivalents.
- Pair with `-Delastic-vram=true` (`lot9-elastic`) for 8 GB VRAM operation.

## Log

- 2026-12-10 created (OPEN).
