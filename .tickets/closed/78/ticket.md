---
id: 78
title: Voice E2E TTFA latency instrumentation & millisecond breakdown (tau voice + neutrino-serve)
status: CLOSED
priority: high
area: audio
target: lot14-voice
depends: 75
created: 2026-12-14
---

## Description

Measure and break down every millisecond of end-to-end voice latency in `tau voice` + `tau daemon` + `neutrino-serve` before applying optimizations ("Measure, then optimise").

### Context
- VoXtream3 standalone warm TTFA on RTX 3090 is **32.7 ms** (`#74`), yet live `tau voice` turns currently show `ttfa_ms ~ 800–1360 ms` (median ~`1000 ms`, plus STT before `turn_start_ns` and PipeWire playback buffer after).
- Before refactoring the splitter, CUDA streams, or PipeWire lifecycle (`#79`, `#80`), we need an exact per-hop latency table on real French turns (warm vs cold, short vs long first sentence, concurrent LLM decode vs idle).

### Instrumentation Scope

1. **Client-side hop timestamps (`tau/src/voice/root.zig`, `tau/src/voice/audio.zig`)**
   - `rec_stop_dsp_ms`: `stopRecordingAndSubmit` (`pw-cat` kill + `processVoicePcm` + WAV encode).
   - `stt_ms`: `POST /v1/audio/transcriptions` round-trip.
   - `ttft_ms` + KV cache hit (`cached_tokens / prompt_tokens` from `turn_done`): `turn_start_ns` → first LLM token.
   - `first_chunk_ms`: first LLM token → `splitter.pushDelta` emitting chunk #0 (and chunk #0 byte/word length + boundary type: clause vs sentence vs tool-flush).
   - `tts_queue_wait_ms`: `enqueueTts` → `ttsWorkerMain` dequeue (isolates the `15 ms` polling loop).
   - `player_spawn_ms`: `audio.Player.start` (`pw-cat --playback` fork/exec).
   - `tts_http_first_byte_ms`: `POST /v1/audio/speech` send → first PCM byte received.
   - `e2e_speech_to_audio_ms`: `[SPACE]` release → first PCM byte written to PipeWire (`+ playback_latency_ms`).

2. **Server-side TTS phase breakdown (`neutrino/src/audio/tts/voxtream3.zig`, `neutrino/src/serve/audio_http.zig`)**
   - Log or emit response headers (`X-Neutrino-Tts-Ensure-Ms`, `X-Neutrino-Tts-Phone-Ms`, `X-Neutrino-Tts-Prefill-Ms`, `X-Neutrino-Tts-First-Frame-Ms`, `X-Neutrino-Tts-Opening-Silent`, `X-Neutrino-Tts-Attempts`) for:
     - `ensureOnGpu()` (0 ms warm vs elastic shrink + PCIe DMA cold)
     - `espeak-ng` phonemization + `phone_former`
     - `temp_former` prompt prefill (prefix hit vs miss)
     - `opening_buf` silent frames held by `start_retry_frames = 12` and retry attempt count (`1..3`)
     - GPU SM clock and temperature (`nvidia-smi`).

### Deliverable & Acceptance Criteria
- [x] Structured per-turn breakdown logged in `tau voice` (`--bench-text` / `--bench-wav` / `--no-play`) plus server-side `[tts]`/`[stt]` stage timings in `neutrino-serve`.
- [x] Baseline table recorded in this ticket's log (RTX 3090, `voice-1m`, SM 1965–1980 MHz, 35–44 °C, 21.45 GiB VRAM, `thinking=off`).
- [x] Rank the top bottlenecks by measured milliseconds to confirm priorities for `#79` and `#80`.

### Measured Baseline (2026-12-14, RTX 3090, SM 1965–1980 MHz, 35–44 °C, 21.45 GiB, `voice-1m`, `thinking=off`)

| Turn | STT | TTFT (`kv hit`) | `split_wait` (`chunk0`) | `q_wait` | `tts_http_fb` (server breakdown) | **TTFA** | **E2E** | LLM dec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T0_cold` | — | 1797 ms (`0/851 0%`) | 79 ms (`31B`) | 7 ms | 736 ms (`ensure=627ms[cold] phone=32.8[miss] prefill=65.8[miss] f=8.9`) | **2621 ms** | 2621 ms | 48.2 tok/s |
| `T1_warm_short` | — | 154 ms (`832/897 92%`) | 79 ms (`22B`) | 7 ms | 26 ms (`ensure=0 phone=6.6[hit] prefill=11.6[hit] f=7.7`) | **267 ms** | 267 ms | 113.1 tok/s |
| `T2_warm_no_comma` | — | 160 ms (`896/943 95%`) | **182 ms** (`55B`) | 4 ms | **57 ms** (`phone=22.1[hit] prefill=11.7[hit] f=22.6` — stream-0 stall) | **403 ms** | 403 ms | 88.0 tok/s |
| `T3_warm_wav_stt` | 292 ms (cold) | 217 ms (`896/996 89%`) | 74 ms (`33B`) | 3 ms | 27 ms (`phone=7.6[hit] prefill=11.5[hit] f=7.9`) | **322 ms** | **614 ms** | 135.4 tok/s |
| `T4_warm_normal` | — | 178 ms (`960/1028 93%`) | 80 ms (`27B`) | 12 ms | **40 ms** (`phone=9.8[hit] prefill=11.6[hit] f=18.2` — stream-0 stall) | **311 ms** | 311 ms | 76.2 tok/s |
| `T5_warm_contention` | — | 648 ms (`1024/1069 95%`) | 29 ms (`4B`) | 0 ms | **47 ms** (`phone=5.4[hit] prefill=21.1[hit] f=20.8`) | **726 ms** | 726 ms | 69.5 tok/s |

**Key findings (proven vs refuted):**
1. **Warm TTFA is already 267–403 ms** (post `BodyWriter.writer.flush()` fix + `thinking=off`).
2. **#1 warm bottleneck**: `ttft = 154–217 ms` (55% of TTFA) — caused by `ElasticExpertPool` slab pressure when STT+TTS occupy ~1.35 GiB VRAM under `22000 MiB` ceiling + 64-token KV page boundary tail re-prefill.
3. **#2 warm bottleneck**: `split_wait = 74–182 ms` (30–45% of TTFA) — worst on comma-less first sentences (`T2: 182 ms`), addressed by `#79` first-chunk tightening and eliminated by `#80` word-in/frame-out streaming.
4. **#3 warm bottleneck**: CUDA stream-0 serialization between concurrent Qwen4 decode and VoXtream3 TTS (`25.9 ms` idle vs `40–57 ms` under LLM overlap: `phone` 3.3× slower, `first_frames` 2.4–3.0× slower) → fixed in `#79` via dedicated `CU_STREAM_NON_BLOCKING`.
5. **#4 cold bottleneck**: `ensure=627.4ms` + voice prefix cache miss `98.6ms` (`736 ms` on T0) → hidden via async `POST /v1/audio/warm` in `#79`; `q_wait = 3–12 ms` → `0 ms` via condvar wakeup.
6. **Refuted hypotheses**: `opening_silent=0 attempts=1` on 10/10 TTS calls (silence retry adds 0 ms); `pw-cat --playback` spawns in `0.7 ms` (no pre-spawn needed, only tune `--latency` `40ms -> 20ms`).

## Log

- 2026-12-14 created (OPEN)
- 2026-12-14 instrumented neutrino-serve (`[tts]`/`[stt]` stage breakdown) and tau voice (`--bench-text`/`--bench-wav`/`--no-play` hop breakdown) and recorded full RTX 3090 baseline table.
- 2026-12-14 OPEN -> CLOSED: Baseline measured and logged on RTX 3090 (267-403 ms warm TTFA, 2621 ms cold T0).

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
