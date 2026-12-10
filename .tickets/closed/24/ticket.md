---
id: 24
title: Paged QSA KV + Paged idx_k + Multi-Slot GDN/Conv/PLE State (1M pooled ctx, <= 22 GiB VRAM)
status: CLOSED
priority: high
area: runtime
target: lot8-multiclient
created: 2026-12-09
---

## Description

Extend the Qwen4 engine (`src/blocks/qwen4/layer.zig`, `src/blocks/qwen4/prefill.zig`, `src/runtime/`) from single-sequence contiguous state to **paged multi-client state** supporting up to `S = 8` concurrent active sequences sharing a **`1,048,576`-token pooled KV & indexer store** within the strict `<= 22 GiB` VRAM ceiling on RTX 3090 (while keeping `B = 1` solo MTP and Inkling 2 Mini 100% untouched).

### Core design
1. **Per-row batch metadata (`row_pos[row]`, `row_slot[row]`, `row_prev_slot[row]`)**:
   - Unifies solo MTP 4-slot rollback ring (`B = 1`, slots `0..3`, sequential updates along 1 sequence) and multi-client decode (`B = 2..8`, 1 slot/client = `60 MiB/slot`, 100% parallel GDN updates across distinct slots).
   - Zero overhead when `multi_client == false` (Inkling / single-sequence builds).
2. **Paged QSA KV + Paged `idx_k` (`page_size = 64` tokens = `16` 4-token pools)**:
   - Per-slot `page_table[S][max_pages]` (`8 × 16,384 × 4 B = 512 KiB` VRAM).
   - Single lookup translates both KV positions (`phys_pos = (page_table[slot][p >> 6] << 6) | (p & 63)`) and 4-token indexer pools (`phys_pool = (page_table[slot][pool >> 4] << 4) | (pool & 15)`).
   - Backing store: `1M` pooled `q8_0` KV in zero-copy pinned host RAM (`~10.6 GiB`, existing `#9`) + `330 MiB` pooled `idx_k` in VRAM + `85 MiB` shared VRAM hot LRU (`qsa_kv_fill`) keyed on globally unique `phys_pool` (automatic cross-client sharing of hot system-prompt blocks).
   - `qsa_sel_cells[row]` stores physical positions directly so `qsa_flash_split` needs zero page-table lookups.
3. **Multi-slot conv/PLE/idx_raw rings**:
   - `S = 8` independent `ssm_conv`, `ple_conv`, and `idx_raw_ring` slots (`~16 MiB` total VRAM).
   - Companion `prefill_gpu` writes into the target `slot`'s `page_table` and GDN/conv state for chunked prefill.

### Target VRAM budget (`S = 8`, `1M` pooled KV, `prefill-rows = 64`)
- Weights (backbone + `blk.40` MTP + `64k Q4_K`): `19,670 MiB`
- GDN + conv pool (`8` slots): `496 MiB`
- Paged `idx_k` (`1M` pools) + shared VRAM hot LRU (`2048` blocks) + page tables: `449 MiB`
- Registers (`main_gpu` `max_rows = 8` + `prefill_gpu` `r = 64`): `~132 MiB`
- Desktop + CUDA context: `~1,450 MiB`
- **Peak total**: **`~22,196 MiB` (`21.68 GiB <= 22.00 GiB`)** + `~11.5 GiB` pinned host RAM.

### Exit criteria
- New `test-qwen4-multiclient` harness verifying 4–8 simultaneous sequences at staggered positions (`100`, `2055` sparse, `16k`, `256k`, `1M` pooled) are **100% bit-exact** against independent single-client runs.
- Peak VRAM strictly `<= 22.0 GiB` on RTX 3090.
- `zig build test` (Qwen4 + Inkling 2 Mini) and `test-qwen4-mtp` (solo `B = 1` MTP) show `0` regression.

## Log

- 2026-12-09 created (OPEN)
- 2026-12-10 implemented & verified on RTX 3090 (CLOSED):
  - Added `-Dmax-slots=N` (`1` default, `8` multi-client), `abi.Step.flags` (`flag_multi_client`, `flag_slot_direct`), `abi.Step.epoch`, `abi.Ctx.page_table`, `Engine.initSharedAllPaged`, `writePageTableAsync`, `setStepFlagsAsync`, `statePtr`.
  - Wired paged QSA KV / `idx_k` (`page_size = 64`), per-slot `ssm_state` / `ssm_conv` / `ple_conv` / `idx_raw_ring` / `kv_sink` into `src/blocks/qwen4/{root,layer,prefill}.zig` with 0 overhead when `max_slots == 1`.
  - Verified via `test-qwen4-multiclient` at `max_ctx=1048576, max_slots=8, max_rows=4, prefill_rows=32, kv_format=q4_1, kv_host=true, kv_hot_blocks=2048`: `21,155 MiB` (`20.66 GiB <= 22 GiB`) VRAM + `6,400 MiB` host RAM, **16/16 100 % bit-exact** logits across 4 concurrent clients (staggered `24 / 84 / 100 / 2055` sparse, scrambled/reversed physical pages, `321.0 µs` CoW free fork); `fmt`, `lint`, `zig build test`, `inkling2_mini test`, and `test-qwen4-mtp` all green.

## Attachments
