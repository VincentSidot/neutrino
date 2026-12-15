---
id: 77
title: Memory & allocator audit across neutrino & tau (Arena, FixedBufferAllocator, GPA/SMP, sentinel safety)
status: CLOSED
priority: medium
area: runtime
target: audit-memory
created: 2026-12-14
---

## Description

Systematic code review of memory management and allocator choices across both **`neutrino`** and **`tau`** to verify we use the right allocator strategy for each lifetime/workload and eliminate unnecessary heap churn or subtle sentinel/leak bugs.

### Audit Checklist

1. **Per-request / per-turn lifetimes (`ArenaAllocator` vs raw `gpa`)**
   - `tau/src/daemon/routes.zig`, `tau/src/core/`, `tau/src/llm/root.zig`, `tau/src/cli/chat.zig`, `tau/src/voice/`: spot places doing dozens of tiny `gpa.alloc` / `std.json.parseFromSlice` / `gpa.print` per HTTP request or SSE line that should use a request-scoped `ArenaAllocator` (or stack `FixedBufferAllocator` for bounded JSON/header/SSE formatting).
   - `neutrino/src/serve/http.zig`, `neutrino/src/serve/audio_http.zig`, `neutrino/src/serve/scheduler.zig`: check per-token SSE serialization, JSON request parsing, and audio chunk encoding for avoidable per-token allocations.

2. **Hot-path zero-alloc & buffer reuse**
   - Decode/prefill loops (`neutrino/src/serve/scheduler.zig`, `src/audio/stt/`, `src/audio/tts/`): confirm scratch buffers are pre-allocated and reused with `.clearRetainingCapacity()`, never reallocated per token/frame.
   - `tau/src/voice/` (`splitter.zig`, `tui.zig`, `audio.zig`): check per-frame TUI rendering (60 FPS / 25ms ticks) and audio capture/playback paths for heap allocations inside loops.

3. **Root allocator selection (Release vs Debug)**
   - Verify what root allocator `neutrino-serve` and `tau` use (`std.process.Init.gpa` — `DebugAllocator` in Debug/ReleaseSafe vs `smp_allocator` in ReleaseFast; check thread contention & RSS overhead under multi-client load).
   - Check pinned host RAM / CUDA memory (`cuMemAllocHost`, `cuMemAlloc`, `mmap` PLE) cleanup on all error paths (`errdefer`).

4. **Sentinel, slice & leak safety**
   - Audit all sentinel allocations (`[:0]u8`, `allocSentinel`, `dupeZ`, `currentPathAlloc`) to ensure frees preserve sentinel types (cf. `tau` `7e866dc`).
   - Run leak-checked `std.testing.allocator` coverage across every `tau` and `neutrino` module (including cancel/error paths).
   - Audit `tau` long-lived daemon structures (`TaskManager.entries`, `TaskManager.events`, `active_cancels`) for unbounded growth over multi-day daemon uptime (add ring-buffer / eviction cap if missing).

### Neutrino Allocator Audit Findings (2026-12-15)

Quantitative scan across `140` Zig files (`77,218` lines):
- Custom Zig allocators currently unused across `src/`: `FixedBufferAllocator` (`0`), `StackFallbackAllocator` (`0`), `MemoryPool` (`0`), `ArenaAllocator.reset(.retain_capacity)` (`0`).
- Good baselines already zero-alloc: `src/serve/sampler.zig`, `src/serve/tool_mask.zig`, and stack host buffers in `src/audio/tts/voxtream3.zig`.

Prioritized action items (`neutrino`):
1. **Per-token heap churn on GPU thread (`src/serve/hub.zig:98-109`)**: `Channel.pushDelta` calls `gpa.dupe(u8, text)` + `queue.append` on every emitted token (`415 tok/s` at `B=8`) and frees on the HTTP thread → replace with pre-allocated contiguous SPSC byte ring (paired with `#92`), `0` allocs/token.
2. **Per-word heap churn in BPE tokenizer (`src/tokenizer/root.zig:1044-1068`)**: `encodeChunk()` allocates & frees `nodes`, `key_buf`, and `pq` per regex word (~150k–300k alloc/free pairs on a 150k-token prompt) → reuse an `EncodeScratch` (`.clearRetainingCapacity()`) + `StackFallbackAllocator(4096)` for short words (`< 64 B`).
3. **HTTP/SSE request scoping (`src/serve/http.zig`, `audio_http.zig`, `openai.zig`)**: dozens of small `gpa.alloc`/`dupe`/`appendSlice` calls per request → use a per-request / per-worker `ArenaAllocator` with `.reset(.retain_capacity)` + stack `FixedBufferAllocator` (`2 KiB`) for SSE chunks, HTTP errors, and `/health`.
4. **Contiguous snapshot pool (`src/serve/page_cache.zig:161-213`)**: `RecurrentSnapshot` (~62.5 MiB) does `100+` separate allocations per checkpoint → single 64B-aligned contiguous slab recycled via fixed-size free-list / `MemoryPool` (single `memcpy` clone & single L3 NVMe write).
5. **Auxiliary engine call scratch (`src/audio/tts/voxtream3.zig:963`, `src/audio/jev/engine.zig`)**: retain reusable `ArenaAllocator` (`.reset(.retain_capacity)`) + `state_counter.clearRetainingCapacity()` on engine structs for `0` steady-state heap allocs.
6. **Root allocator in `ReleaseSafe` (`src/serve/main.zig:108`)**: benchmark `init.gpa` vs `std.heap.smp_allocator` under `B=8` + concurrent audio/HTTP traffic.

### Deliverables
- Written audit report with concrete findings prioritized by impact (leaks / unbounded growth / hot-path allocs / ergonomics).
- Refactoring PRs/commits for the highest-value improvements, verified with `zig build test` + `zig build lint` + benchmarks if hot paths change.

## Log

- 2026-12-14 created (OPEN)
- 2026-12-15 note: Completed neutrino allocator audit: 0 uses of FixedBufferAllocator/StackFallbackAllocator/MemoryPool/Arena.reset(.retain_capacity); identified 5 high-ROI targets (hub.zig per-token gpa.dupe, tokenizer 150k-300k allocs/prompt, HTTP per-worker Arena + stack FBA, RecurrentSnapshot single-slab pool, voxtream3/jev call arena) + ReleaseSafe init.gpa vs smp_allocator check.
- 2026-12-15 OPEN -> CLOSED: Allocator audit & pass completed across both tau (tau #2) and neutrino: (1) hub.zig SPSC inline 16 KiB buffer & tokenizer/root.zig stack/EncodeScratch landed in #92; (2) page_cache.zig RecurrentSnapshot upgraded to single 64B-aligned contiguous slab (1 alignedAlloc + 1 memcpy on clone, 2 frees vs 100+, unit tested); (3) http_transport.zig StackFallback(N) zero-alloc stack-first allocator wired into respondJsonError (1 KiB), control_http /health & /v1/models (1-2 KiB), and chat_http SseChatContext/SseCompletionContext per-token SSE scratch (2 KiB) + per-request ArenaAllocator in handleChatCompletions/handleCompletions; (4) JevEngine reusable call_arena (.reset(.retain_capacity)) + stack [320]f32 pad; (5) Voxtream3Tts retains state_counter across calls. Verified 0 lint warnings, 0 leaks, 0 PTX diff, voice-1m & solo-32k builds green.

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
