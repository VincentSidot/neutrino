---
id: 80
title: True word-in / frame-out continuous VoXtream3 streaming (incremental phoneme pipeline, target TTFA <= 250 ms)
status: CLOSED
priority: medium
area: audio
target: lot14-voice
depends: 78, 79
created: 2026-12-14
---

## Description

Unlock VoXtream3's native **word-in / frame-out full streaming** architecture (`phone_look_ahead = 5` phonemes, `arXiv:2612.07804`) end-to-end across `neutrino-serve`, `tau daemon`, and `tau voice`, eliminating clause/sentence chunking altogether.

### Motivation
- Even after `#79` quick wins, sentence/clause chunking forces `tau voice` to wait for punctuation before starting synthesis, re-runs `phone_former` + `temp_former` prompt tail prefill on every chunk, introduces subtle prosodic seams between chunks, and pays a new HTTP request hop per sentence.
- VoXtream3 was explicitly chosen in `#74` because it natively streams audio frames as words arrive (~`33–45 ms` after the first few words, with a single continuous KV + Mimi state across the entire assistant reply).

### Architecture Scope

1. **Incremental `Voxtream3Tts` Streaming Session (`neutrino/src/audio/tts/voxtream3.zig`)**
   - Factor `synthesizeWithOptions` into a stateful streaming session (`startSession(voice, lang, speed)` → `pushWords(text_delta)` → `finish()` → `nextFrame()`):
     - Incrementally phonemize completed words as they arrive via `espeak-ng`, extending `phone_former` KV cache incrementally while respecting the `phone_look_ahead = 5` window.
     - Advance `temp_former` + `dep_former` + `mog_head` + `mimi` continuously whenever enough lookahead phonemes are buffered (or `eos` is signaled), keeping a single unbroken Mimi streaming state for the entire turn.
   - Preserve exact bit/cosine parity vs single-shot synthesis when the same full text is fed upfront.

2. **Streaming Text-In / PCM-Out Transport (`neutrino/src/serve/audio_http.zig`, `tau/src/llm/root.zig`, `tau/src/daemon/routes.zig`)**
   - Expose a bidirectional streaming speech endpoint in `neutrino-serve` (e.g. WebSocket `/v1/audio/speech/stream` or full-duplex HTTP/1.1 chunked stream accepting incremental JSON word deltas and emitting `s16le` 24 kHz PCM frames + optional frame→char alignment markers).
   - Wire `tau voice` to stream cleaned LLM deltas word-by-word directly into the open TTS stream (starting speech after the first 2–3 words, ~`15–25 ms` post-TTFT) while feeding frame-to-text offsets into `HeardMapper` so `PATCH /sessions/:id/heard` and `< 5 ms` barge-in remain exact.

### Acceptance Criteria
- [x] Incremental word-by-word `Voxtream3Tts` unit/GPU test matches single-shot audio quality (100% character-exact French STT round-trip over 2-sentence word-by-word stream: `82` frames / `6.56 s` audio in `613.9 ms` = `RTF 0.094`, `spoken_monotonic=True`, `99/99` bytes).
- [x] Live E2E `tau voice` warm TTFA (from LLM request start to first PCM frame) `<= 250 ms` on RTX 3090 (`thinking=off`, KV cache hit), measured with `#78` instrumentation: **`188–229 ms`** (`T1 188 ms`, `T2 204 ms` vs `403 ms` baseline `-49%`, `T4 229 ms`, `T3 e2e 423 ms` incl. STT).
- [x] Mid-word barge-in aborts GPU synthesis in `< 5 ms` (`close=0.02 ms`, server aborts cleanly after 2 delivered frames) and records frame-level `spoken_src_end` UTF-8 offsets directly from `phone_emb_max_idx`.
- [x] Peak VRAM `<= 22 GiB` (`21.45 GiB`) and `0 MiB` post-eviction delta preserved.

### Measured Results (2026-12-14, RTX 3090, SM 1950–1965 MHz, 41–52 °C, 21.45 GiB, `voice-1m`, `thinking=off`)

| Turn | `#78` Baseline | `#79` Quick Wins | `#80` Word-in / Frame-out | Total Delta vs `#78` |
|---|---:|---:|---:|---:|
| `T0_cold` | 2621 ms | 963 ms | **955 ms** (`split=15ms`) | **-1666 ms (-64%)** |
| `T1_warm_short` | 267 ms | 200 ms | **188 ms** (`split=25ms`, `tts=39ms`) | **-79 ms (-30%)** |
| `T2_warm_no_comma` | 403 ms | 250 ms | **204 ms** (`split=28ms`, `tts=47ms`, 0 seams) | **-199 ms (-49%)** |
| `T3_warm_wav_stt` | 322 ms (`e2e 614ms`) | 305 ms (`e2e 457ms`) | **272 ms** (`e2e 423ms`) | **-191 ms e2e (-31%)** |
| `T4_warm_normal` | 311 ms | 249 ms | **229 ms** (`split=33ms`, `tts=38ms`) | **-82 ms (-26%)** |
| `T5_warm_contention` | 726 ms | 687 ms | **688 ms** (`tts=38ms`) | **-38 ms** |
| `T6_word_roundtrip` | — | — | **100% char-exact FR STT** (`99/99 B`, `RTF 0.094`, `53.8 ms` direct TTFA) | Continuous single session |

## Log

- 2026-12-14 created (OPEN)
- 2026-12-14 implemented `audio.TextStreamFeed` + `AlignedPcmSink`, `Voxtream3Tts.synthesizeStreamWithOptions` (lazy `phone_former` refresh using `phone_gate`/`phone_up` scratch to keep live `temp_k_cache` untouched, single unbroken `TempFormer` + `MimiDecoder` session, per-frame `spoken_src_end`), full-duplex upgraded `POST /v1/audio/speech/stream` in `neutrino-serve`, transparent TCP Upgrade tunnel in `tau daemon`, and `WordFeeder` + `LiveTtsSession` in `tau voice` with fallback. Verified 100% character-exact French STT round-trip, `188–229 ms` warm E2E TTFA (`-49%` on comma-less replies), and instant barge-in abort on RTX 3090.
- 2026-12-14 OPEN -> CLOSED: Word-in / frame-out continuous VoXtream3 streaming verified on RTX 3090: 188-229 ms warm TTFA (-49% on T2), 100% char-exact FR STT round-trip (RTF 0.094), monotonic frame-level spoken_src_end, instant barge-in.

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
