---
id: 26
title: Iteration-Level Continuous Batching Scheduler + Chunked Prefill + Copy-on-Write Radix Pages
status: CLOSED
priority: high
area: serve
target: lot8-multiclient
created: 2026-12-09
closed: 2026-12-10
---

## Description

Build the iteration-level GPU scheduler (`src/serve/scheduler.zig`) replacing the single-request mutex in `Qwen4Session`, managing the `S = 8` active VRAM slots, the `1M`-token physical page allocator, and Copy-on-Write prefix sharing across clients.

### Work items
1. **Physical Page Allocator & Copy-on-Write Radix Tree**:
   - Upgrade `#11` (`src/serve/prefix_cache.zig`) from host-RAM byte copying to physical `64`-token page reference counting (`16,384` pages = `1M` pooled tokens).
   - Multiple concurrent clients sharing a system prompt or RAG document point directly to the **exact same physical KV & `idx_k` pages (0 bytes duplicated, 0 ms copy)**, with automatic Copy-on-Write on the partially filled tail page when diverging.
   - Retain host-RAM GDN/conv recurrent checkpoints (`~63 MiB`, `2.6 ms` restore) for inactive/swapped conversations (`> 8` concurrent clients) and radix branch hits.
2. **Iteration-Level Scheduler Loop**:
   - **Dynamic MTP switching**:
     - `B == 1` (solo client): run full native MTP `K ∈ {1..3}` (`250–343 tok/s`) using 4 GDN slots as the rollback ring.
     - `B >= 2` (multi-client): cleanly drain/commit solo MTP state and run batched decode across all `B` active clients (`1` exact token/step/client, `1` GDN slot/client, zero wasted speculative work).
   - **Interleaved Chunked Prefill**:
     - New/long prompts (e.g. `10k–1M` tokens) execute in `r = 64` chunks (`~45 ms`) interleaved with active decode steps so no client's token stream stalls during a long prefill.
   - **Per-client sampling & stop sequences**:
     - Independent `Sampler` (`temperature`, `top_p`, `top_k`, `seed`), `StreamDecoder`, `<think>` split, `max_tokens`, and `stop` matcher per active slot.
3. **Graceful preemption & eviction**:
   - If the `1M` page pool fills or `> 8` clients are active, evict unreferenced radix leaves first, then checkpoint and swap idle/queued GDN slots to host RAM (`2.6 ms`).

### Exit criteria
- Stress test with 8–12 simultaneous requests (mixed short + long prompts, shared & disjoint prefixes, greedy + sampled) producing 100% deterministic/exact outputs with zero slot/page leaks and VRAM `<= 22 GiB`.

## Log

- 2026-12-09 created (OPEN)
- 2026-12-10 closed (CLOSED): Implemented `PagePool` + `RadixPageCache` (`src/serve/page_cache.zig`), `ContinuousScheduler` (`src/serve/scheduler.zig`) with interleaved chunked prefill, CoW radix pages, host-RAM `swapOut` preemption, per-client sampling/stop/streaming, and dynamic solo MTP switching. Verified on RTX 3090 (`test-qwen4-scheduler`, `1M` ctx × `8` slots × `B=8` + MTP): `21,941 MiB <= 22 GiB`, 12 simultaneous requests (`81` steps, `peak_decode_B=8`), 10/10 greedy 100 % bit-exact (incl. `swapOut` + 192-tok CoW hits + 2060-tok sparse QSA), 2/2 sampled deterministic, 0 slot/page leaks.

## Attachments
