---
id: 42
title: OpenAI Tool Calling Support in neutrino-serve (pi code / coding-agent compatible)
status: CLOSED
priority: high
area: serve
target: lot12-serve
created: 2026-12-10
---

## Description

Add full OpenAI-compatible Tool Calling (`tools`, `tool_calls`, `role: "tool"`, `finish_reason: "tool_calls"`, and multimodal/array text `content` parts) to `neutrino-serve` so coding agents such as `pi code` can use `neutrino` as a native OpenAI provider.

### Plan
1. Inspect Qwen4-35B-A3B's exact `tokenizer.chat_template` in GGUF to match its native `<tools>`, `<tool_call>`, and `<tool_response>` format.
2. Extend `src/tokenizer/root.zig` (`Message` + `renderChat`) to format `tools`, `assistant.tool_calls`, and `role: "tool"` messages.
3. Add `src/serve/tool_call.zig` streaming + non-streaming parser emitting OpenAI `tool_calls` (`id`, `type: "function"`, `function: { name, arguments }`) and `finish_reason: "tool_calls"`.
4. Wire into `src/serve/http.zig` (both solo and multi-client paths, SSE and JSON) and add comprehensive unit tests.

## Log

- 2026-12-10 created (OPEN).
