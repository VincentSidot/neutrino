---
id: 32
title: Multi-Format Chat Templates with GGUF Auto-Detection in src/tokenizer/
status: CLOSED
priority: medium
area: tokenizer
target: lot10-generic
depends_on: [30]
created: 2026-12-10
---

## Description

Generalize `src/tokenizer/root.zig` beyond ChatML/Qwen4 so `neutrino-serve` formats chat prompts accurately for any supported model family.

### Work items
1. Define `pub const ChatFormat = enum { chatml, llama3, gemma, mistral };`.
2. Auto-detect `ChatFormat` from GGUF `tokenizer.chat_template` / `general.architecture` metadata at tokenizer load time (with explicit override option).
3. Implement clean, anti-injection (`allow_special = false` on message bodies) formatters for each family, with unit tests verifying round-trip tokens and `<think>` / reasoning channel support where applicable.

### Exit criteria
- Unit tests cover all 4 chat formats + auto-detection; Qwen4 `test-qwen4-tokenizer` remains 100 % bit-exact against `llama.cpp`.

## Log

- 2026-12-10 created (OPEN, depends on #30)
