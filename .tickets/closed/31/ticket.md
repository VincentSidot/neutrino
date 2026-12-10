---
id: 31
title: Extract Reusable GPU Building Blocks into src/blocks/ops/ (ptx_same verified)
status: CLOSED
priority: medium
area: blocks
target: lot10-generic
depends_on: [30]
created: 2026-12-10
---

## Description

Extract model-agnostic GPU kernel primitives currently embedded inside `src/blocks/qwen4/{layer,prefill}.zig` into reusable `comptime`-parameterized modules under `src/blocks/ops/`, preserving **bit-identical PTX** for Qwen4 (`tools/ptx_same.py`) and zero regressions on Inkling 2 Mini.

### Work items
1. `src/blocks/ops/rope.zig`: Standard RoPE, NeoX RoPE, and multi-axis IMRoPE helpers.
2. `src/blocks/ops/attn.zig`: Paged & contiguous GQA FlashDecoding (`f16`, `q8_0`, `SealKV q4_1` + 2-tier `kv_hot` LRU) for both decode and batched prefill.
3. `src/blocks/ops/moe.zig`: Multi-row deduplicated MoE router (`B = 1..8`), `IQ4_XS`/`Q4_K` `gate_up` & `down`, and opt-in `elastic_vram` indirection (`expertRow`).
4. `src/blocks/ops/gdn.zig`: Gated DeltaNet conv + L2-norm + fused warp-coalesced recurrence & gated RMSNorm.

### Exit criteria
- `tools/ptx_same.py` confirms identical kernel PTX before and after extraction for Qwen4 and Inkling 2 Mini.
- Adding a standard Transformer model (e.g. Llama-3 / Qwen3 dense) requires only a ~150-line model description assembling `src/blocks/ops/`.

## Log

- 2026-12-10 created (OPEN, depends on #30)
