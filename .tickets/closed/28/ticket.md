---
id: 28
title: Free Agent Fork (0.075 ms CoW) & 100% Exact Branch Merge API (Fan-out / Fan-in)
status: CLOSED
priority: medium
area: serve
target: lot8-multiclient
created: 2026-12-09
closed: 2026-12-10
---

## Description

Expose first-class **100% bit-exact** agent branching and merging primitives on top of the paged `1M`-ctx CoW page pool (`#24`, `#26`) and multi-stream HTTP server (`#27`), with zero lossy state approximation (preserving exact DeltaNet recurrence and exact QSA cross-attention).

### Primitives
1. **Free Agent Fork (`POST /v1/sessions/{id}/fork`, `0-copy KV`, `~75 µs`)**:
   - Copies the parent's `page_table` (`6–32 KiB`) and increments physical page `refcount` for all QSA KV and `idx_k` pages (**0 bytes of KV duplicated, 0 ms copy**; Copy-on-Write only on a partial tail page upon first divergent token).
   - Clones the `63 MiB` Gated DeltaNet + conv recurrent state via a single async VRAM-to-VRAM `cuMemcpyDtoDAsync` (`~75 µs` on RTX 3090), or lazily keeps a host-RAM checkpoint if > `S = 8` forked children are created simultaneously.
   - Enables instant spawning of `N` parallel sub-agents at `100k–500k` context running together in the same GPU batch (`B = 2..8`).
2. **100% Exact Branch Merge (`POST /v1/sessions/merge`)**:
   - **Longest-Branch CoW + Fast Delta Replay**: automatically selects the longest/highest-overlap branch as the base via free fork (`0.075 ms`, zero recompute), then prefills only the delta tokens of the other branches via chunked batched prefill (`~1,350–1,750 tok/s`).
   - **Fan-out / Fan-in**: parent retains its exact pre-fork state (`0 ms` restore) and ingests only the sub-agents' generated outputs/summaries, avoiding any recompute of the shared `100k+` prefix while keeping 100% bit-exact logits.
3. **Session lifecycle & explicit retention**:
   - `GET /v1/sessions` (active/parked session tree, shared vs private page counts), `DELETE /v1/sessions/{id}` (immediate slot & unshared page release), plus automatic prefix-tree sharing for stateless OpenAI `/v1/chat/completions` callers.

### Exit criteria
- End-to-end test verifying:
  - Forking 4 agents at `> 2048` sparse context costs `< 1 ms` and duplicates `0` KV pages.
  - Merged branch output is **100% bit-exact** against a cold sequential prompt containing the concatenated branches.
  - Deleting forked children returns all private pages cleanly with zero leaks.

## Log

- 2026-12-09 created (OPEN)
- 2026-12-10 closed (CLOSED): Implemented persistent branchable sessions (`createSession`, `forkSession` 0-copy KV + async D2D VRAM clone, `mergeSessions` Longest-Branch CoW + Fast Delta Replay, `submitOnSession`, `deleteSession`, `listSessions`) in `src/serve/scheduler.zig` and HTTP endpoints `/v1/sessions` + `session_id` in `src/serve/http.zig`. Verified on RTX 3090 (`test-qwen4-scheduler` Phase 4): 4 forks at 2055-tok sparse ctx in `<= 337.9 us` (0 KV pages copied), merge reused 2070 tok + replayed 20 delta tok in `70.7 ms`, 10/10 100 % bit-exact vs cold sequential prompt, 0 page leaks.

## Attachments
