---
id: 27
title: Concurrent Multi-Stream HTTP/SSE Server + Live Multi-Client UI Telemetry
status: CLOSED
priority: medium
area: serve
target: lot8-multiclient
created: 2026-12-09
closed: 2026-12-10
---

## Description

Upgrade `src/serve/http.zig`, `src/serve/main.zig`, and `src/serve/ui.html` to serve multiple concurrent OpenAI-compatible HTTP/SSE clients simultaneously against the continuous batching scheduler (`#26`).

### Work items
1. **Concurrent connection workers (`src/serve/http.zig`)**:
   - Spawn a worker thread (or thread pool) per accepted HTTP connection instead of serializing requests behind a global session mutex.
   - Submit generation requests to `Scheduler` with a per-request bounded delta queue + condition variable, streaming SSE chunks (`data: {...}\n\n`) as soon as each GPU iteration emits a token.
   - Detect client disconnect (`BrokenPipe` / `ConnectionResetByPeer`) and immediately signal cancellation to the scheduler so its VRAM slot and unshared KV pages are freed on the next iteration.
2. **Live multi-client telemetry (`/health` + `src/serve/ui.html`)**:
   - Extend `GET /health` JSON with: `active_slots`, `max_slots`, `queued_requests`, `kv_used_tokens`, `kv_total_tokens` (`1,048,576`), `aggregate_decode_tps`, `shared_prefix_pages`, `vram_used_mib`, `vram_total_mib`.
   - Display live multi-client pills in `src/serve/ui.html` (active slots `B/8`, pooled KV usage, aggregate `tok/s`).
3. **End-to-end load benchmark**:
   - Benchmark script (`tools/bench_multiclient.py`) firing `1`, `2`, `4`, and `8` concurrent streaming requests against `neutrino-serve` and reporting TTFT, per-client `tok/s`, aggregate `tok/s`, and peak VRAM.

### Exit criteria
- 8 concurrent SSE clients stream cleanly in parallel with zero dropped tokens, immediate cancellation cleanup on `Ctrl-C`, and live telemetry verified in `/health` and Web UI.

## Log

- 2026-12-09 created (OPEN)
- 2026-12-10 closed (CLOSED): Implemented `serveMultiClient` (`MultiClientHub`, ref-counted per-request `Channel`, non-blocking `/health` telemetry, immediate disconnect cancellation) in `src/serve/http.zig`, wired into `src/serve/main.zig`, added live `slots`/`KV`/`tok/s` header pills to `src/serve/ui.html`, and added `tools/bench_multiclient.py`. Verified live on RTX 3090 (`1M` ctx × `8` slots × `B=8` + MTP solo, `21,941 MiB <= 22 GiB`, `1935 MHz`, `56.9 °C`): `B=1` `157.5 tok/s`, `B=2` `222.7 tok/s`, `B=4` `321.0 tok/s`, `B=8` `413.2 tok/s` aggregate decode (`321.5 tok/s` wall incl. prefill), abrupt disconnect freed slot in `123.8 ms`, 0 leaks.

## Attachments
