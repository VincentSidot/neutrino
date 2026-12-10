---
id: 35
title: Unlock Prefill r=512 & r=1024 via Generic Comptime Register Aliasing (< 22 GiB VRAM)
status: CLOSED
priority: high
area: runtime
target: lot11-prefill
created: 2026-12-10
---

## Description

Push `qwen4_prefill` past `3,057 tok/s` (`r=256`) by unlocking `prefill-rows=512` and `prefill-rows=1024` while staying strictly under the `22 GiB` card VRAM ceiling (`AGENTS.md`).

Currently `qwen4_prefill` allocates all scratch registers sequentially (`~707 KiB/tok` -> `181 MiB` at `r=256`, `362 MiB` at `r=512`, `724 MiB` at `r=1024`), even though `PLE`, `HC_MIX`, `GDN`, `QSA`, and `MoE` scratch buffers have 100 % disjoint lifetimes.

### Plan
1. Add generic `alias_group: u8 = 0` to `model.desc.Register`, `model.budget.vram`, and `runtime.Layout` (`group 0` persistent; non-zero groups overlaid on the same base offset, 0 % impact on default/Inkling/decode builds).
2. Assign disjoint `alias_group`s (`1=PLE`, `2=GDN`, `3=QSA`, `4=MoE`, `5=HC_MIX`) in `src/blocks/qwen4/prefill.zig` and adapt `qsa_prefill_splits` (`2` for `r>=512`, `4` for `r<512`) so `r=512` uses LESS VRAM than old `r=256` (`~156 vs 181 MiB`) and `r=1024` fits `< 22 GiB`.
3. Verify exactness (`top-1` 100 %, `KL < 1e-3`), VRAM `< 22 GiB`, and benchmark `r=256`, `r=512`, and `r=1024` on RTX 3090.

## Log

- 2026-12-10 created (OPEN); baseline `r=256`: `3,057.4 tok/s` (`334.9 ms` / 1024 tok, `181 MiB` prefill regs, `21,229 MiB` card VRAM).
- 2026-12-10 closed (CLOSED):
  - Added generic `alias_group: u8 = 0` to `model.desc.Register`, `model.budget.vram`, and `runtime.Layout`.
  - Overlaid disjoint scratch groups (`PLE`, `GDN`, `QSA`, `MoE`, `HC_MIX`) in `src/blocks/qwen4/prefill.zig`, set `qsa_prefill_splits = 2` for `r >= 512`, and bumped `tile_t = 64` on `prefillSplitKQ8Gemm` + `tile_t = 32` on `hc_gate_mix` for `r >= 512` (`STACK: 0`).
  - Verified on RTX 3090 (`fmt`/`lint`/`test` + `inkling2_mini` + `test-qwen4-prefill`, all `top-1` 100 % exact):
    - `r=256`: `prefill_regs` `181 → 70 MiB` (`-61 %`), `3,079.4 tok/s` (`332.5 ms` / 1024 tok, `8.20x`, `KL=3.577e-4`, `21,119 MiB`).
    - `r=512`: `prefill_regs = 141 MiB`, `3,418.7 tok/s` (`299.5 ms` / 1024 tok, `9.11x`, `3,278.3 tok/s` / 2048 tok, `KL=2.264e-5`, `21,189 MiB`).
    - `r=1024`: `prefill_regs = 283 MiB`, **`3,698.4 tok/s`** (`276.9 ms` / 1024 tok, **`9.85x`**, `3,538.4 tok/s` / 2048 tok, `KL=1.030e-4`, `21,331 MiB <= 22 GiB`).
