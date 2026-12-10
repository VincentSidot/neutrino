---
id: 43
title: Live Metrics Dashboard (/metrics UI + /v1/metrics JSON API)
status: CLOSED
priority: high
area: serve
target: lot12-serve
created: 2026-12-10
---

## Description

Add a structured in-memory telemetry ring buffer (`GET /v1/metrics` JSON API, agent-readable via `curl`) and a dedicated live dashboard (`GET /metrics`, linked from the main Web UI) showing real-time generation stats, prefill/decode tok/s, TTFT, MTP acceptance, prefix cache hit rate, tool calls, VRAM/KV usage, SVG sparklines, and recent request history.

## Log

- 2026-12-10 created (OPEN).
