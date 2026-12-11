---
id: 30
title: Model-Agnostic Serving Layer (ServeSpec, generic Layout.recurrent_slots, ContinuousScheduler(Spec))
status: CLOSED
priority: high
area: serve
target: lot10-generic
created: 2026-12-10
---

## Description

Decouple `src/serve/` (`page_cache.zig`, `elastic_moe.zig`, `scheduler.zig`, `http.zig`, `main.zig`) from hardcoded `qwen4_35b_a3b` / `[30]ssm_state` / `[10]idx_raw` assumptions using zero-overhead Zig `comptime` generics so any model (pure Transformer or hybrid SSM/Attention, dense or MoE, with or without PLE/MTP) plugs directly into the multi-client 1M scheduler, CoW radix cache, Free Fork/Merge, Elastic VRAM, and HTTP/SSE server.

### Work items
1. **Generic state slot metadata in `src/runtime/layout.zig`**:
   - Expose `comptime per_slot_state: []const PerSlotState` listing every per-sequence VRAM state slice (`ssm_state`, `ssm_conv`, `ple_conv`, `idx_k` raw ring, `kv_sink`, etc.) with its `(layer, field, slot_stride_bytes, copy_bytes)` derived automatically from the model's `StateSlot` definitions.
   - Pure Transformer models have `per_slot_state.len == 0` (0-byte `RecurrentSnapshot`, 0 µs free fork, 0 ms swap).
2. **Generic `RecurrentSnapshot` in `src/serve/page_cache.zig`**:
   - Replace hardcoded `[30]` / `[10]` Qwen4 arrays with a flat slice-of-slices (`buffers: [][]u8`) sized directly from `per_slot_state`.
3. **Comptime `ServeSpec` + `ContinuousScheduler(Spec)` + `ElasticExpertPool(Spec)`**:
   - Define `qwen4_35b_a3b.serve_spec` (providing `model_id`, `MainModel`, `PrefillModel`, `DraftModel`, `has_ple`, `elastic_experts`).
   - Parameterize `ElasticExpertPool(Spec)`, `ContinuousScheduler(Spec)`, and `http.serveMultiClient(Spec)` over `comptime Spec: type` with zero runtime vtable overhead.

### Exit criteria
- Zero hardcoded `qwen4` imports inside `page_cache.zig`, `elastic_moe.zig`, `scheduler.zig`, or `http.zig` (only `main.zig` selects the active `Spec` from `-Dtarget-model`).
- `zig build test`, `zig build test -Delastic-vram=true`, `zig build -Dtarget-model=inkling2_mini test`, `zig build lint` clean, and `test-qwen4-scheduler` 100 % bit-exact.

## Log

- 2026-12-10 created (OPEN)
- 2026-12-11 note: Completed in lot10-generic: ServeSpec (src/serve/spec.zig), generic Layout.per_slot_states / kv_full_buffers / kv_hot_meta_buffers (src/runtime/layout.zig), generic RecurrentSnapshot (src/serve/page_cache.zig), ElasticExpertPoolFor(Spec) (src/serve/elastic_moe.zig), ContinuousSchedulerFor(Spec) (src/serve/scheduler.zig), and spec.default in http.zig. Zero hardcoded qwen4 imports in page_cache/elastic_moe/scheduler/http; 0% PTX change and 100% bit-exact test-qwen4-scheduler Phases 1..5.
