---
id: 156
title: Streaming repetition-loop detector (sequence n-gram entropy + logit entropy) & explicit stop_reason / thinking_budget_hit SSE contract
status: CLOSED
priority: medium
area: serve
target: loop-guard
created: 2026-12-19
---

## Description

Enable high `max_tokens` ceilings (`16384`–`32768`) safely in agentic sessions (`tau` `#30`) by adding a **zero-allocation streaming repetition-loop detector** (combining sequence n-gram entropy + exact period check on token IDs with optional logit-entropy confirmation) and exposing an explicit, OpenAI-compatible **`stop_reason` / `thinking_budget_hit` / `loop_metrics`** contract on SSE and JSON responses across all 3 LLM backends (**Qwen4**, **NemoChonk**, **Muse-Glimmer**).

### Motivation (Observed Live 2026-12-19)
- With `reasoning_effort = "high"`, `<think>` consumes `1.5k–3k` tokens; a `4096` `max_tokens` ceiling truncates large `edit` / SVG tool calls mid-`<tool_call>` (`finish_reason = "length"`), silently aborting agent loops.
- Raising `max_tokens` to `16384–32768` costs `0 MiB` VRAM and `0 ms` on normal completions, provided degenerate repetition loops are caught in `< 2 s` and `tau` receives an explicit stop diagnostic instead of an ambiguous `"length"`.

### Shared Neutrino ↔ `tau` HTTP/SSE Contract (`tau` `#30`)

#### Request (`POST /v1/chat/completions`)
- `max_tokens` / `max_completion_tokens`: default server fallback raised from `10240` to `16384` (still respects explicit client values up to `max_ctx`).
- `thinking_budget_tokens`: existing soft `</think>` / `[/THINK]` cap (already wired on Qwen4, NemoChonk, Muse-Glimmer).
- `loop_detection: ?bool` (default `true` when omitted; `false` disables loop abort cleanly for deterministic benchmarks/tests).

#### Response (final SSE chunk with `finish_reason != null` AND non-streaming JSON)
- `choices[0].finish_reason`: remains strict OpenAI-compatible (`"stop" | "tool_calls" | "length"`).
- `choices[0].stop_reason`: explicit machine-readable termination cause:
  - `"eos"` (`finish_reason = "stop"`) — natural model EOS/EOT token.
  - `"stop_sequence"` (`finish_reason = "stop"`) — user `stop` sequence matched.
  - `"tool_calls"` (`finish_reason = "tool_calls"`) — one or more valid tool calls parsed.
  - `"max_tokens"` (`finish_reason = "length"`) — hit `max_tokens` / `max_completion_tokens` ceiling.
  - `"repetition_loop"` (`finish_reason = "length"`) — aborted early by the streaming repetition-loop detector.
  - `"cancelled"` (`finish_reason = "stop"`) — cooperatively cancelled via `POST /v1/cancel`.
- `usage.thinking_budget_hit: bool` (present when `true`, or always boolean): `true` if `thinking_budget_tokens` force-closed the thinking block during this turn.
- `usage.loop_metrics` (present only when `stop_reason == "repetition_loop"`):
  ```json
  {
    "window_tokens": 256,
    "unique_ngram_ratio": 0.14,
    "period_tokens": 38,
    "mean_entropy": 0.012
  }
  ```
  (`mean_entropy` omitted / `null` on greedy runs without `include_entropy=true` so greedy decode retains **0 extra D2H overhead**).

### Detector Design (`src/serve/loop_detector.zig`, shared across all 3 engines)

- **Zero heap allocations in inner decode loop**: fixed stack/ring buffer of the last `W = 512` emitted token IDs + fixed small ring of the last `128` step logit entropies (when computed in stochastic or `include_entropy` mode).
- **Two-signal hybrid guard (eliminates false positives on structured code / SVG / tables)**:
  1. **Sequence n-gram entropy (`0 D2H`, `~2 µs` every 16 tokens)**: over the trailing `256` tokens, compute `unique_8gram_ratio = unique_8grams / total_8grams` using a fixed stack hash set (256-slot open-addressing table). Structured SVG/JSON/code still changes coordinates/identifiers (`ratio >= 0.50`), whereas loops collapse to `< 0.25`.
  2. **Confirmation signal** (triggers abort ONLY when `unique_8gram_ratio < 0.25` AND at least one of):
     - **Exact period lock**: trailing suffix matches an exact period `P in [8..128]` repeated `>= 5` consecutive times (or `P in [1..7]` repeated `>= 24` consecutive times).
     - **Logit-entropy lock** (when stochastic / `include_entropy` provides per-step entropy for free): `mean_logit_entropy(last 128 tok) < 0.08 nats` AND `unique_8gram_ratio < 0.22` (confirms induction-head autopilot copy).
- **Channel awareness**:
  - If a loop is detected **inside `<think>` / `[THINK]`** and the thinking block is still open, consider either aborting with `"repetition_loop"` or force-closing `</think>` once (document policy cleanly; aborting cleanly with `stop_reason = "repetition_loop"` is simplest and most predictable for `tau`).
- **Metrics & logging**: log `stop=<stop_reason>` in HTTP request summary lines and record `stop_reason` in `MetricsStore` recent-request ring.

### Exit Criteria
- Unit tests in `src/serve/loop_detector.zig`:
  - Triggers cleanly on short period (`P=1..4`), medium period (`P=24`), long period (`P=96`) loops, and low-entropy + low-unique-ngram autopilot loops.
  - **0 false positives** on real SVG paths (`renard-real.svg`), repetitive Markdown tables, Zig switch blocks, and JSON arrays with incrementing IDs/coordinates.
  - `loop_detection: false` never aborts.
- Wired uniformly into `Qwen4` (`scheduler.zig` / `session.zig`), `NemoChonk` (`nemochonk_backend.zig`), and `Muse-Glimmer` (`glimmer_backend.zig`), plus `openai.zig` SSE & non-stream JSON serializers.
- End-to-end SSE test confirming exact `finish_reason`, `stop_reason`, `usage.thinking_budget_hit`, and `usage.loop_metrics` fields match `tau` `#30`.
- `python3 tools/qa.py --fast` passes 9/9 with 0 warnings and 0% decode tok/s regression.

## Log

- 2026-12-19 created (OPEN)
- 2026-12-19 note: Implemented zero-alloc hybrid LoopDetector (src/serve/loop_detector.zig: unique 8-gram sequence entropy + exact period lock or logit-entropy autopilot lock, 0 D2H on greedy) + OpenAI-compatible SSE/JSON contract (choices[0].stop_reason, usage.thinking_budget_hit, usage.loop_metrics, loop_detection default true, default max_tokens raised to 16384) across Qwen4, NemoChonk, and Muse-Glimmer. qa.py --fast 9/9 PASS.
- 2026-12-19 OPEN -> CLOSED

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
