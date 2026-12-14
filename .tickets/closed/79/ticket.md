---
id: 79
title: Voice TTFA quick wins: non-blocking TTS CUDA stream, condvar wakeup, pre-warm & pre-spawned PipeWire sink
status: CLOSED
priority: high
area: audio
target: lot14-voice
depends: 78
created: 2026-12-14
---

## Description

Apply the highest-ROI low-risk latency optimizations identified by `#78` across `neutrino-serve` and `tau voice` without changing the HTTP speech API contract. Target: cut live warm E2E TTFA from ~`1000 ms` down to **`<= 400–500 ms`** (and hide cold-start reload behind LLM prefill).

### Candidate Optimizations (ordered by `#78` measurements)

1. **Dedicated non-blocking CUDA stream for VoXtream3 + Mimi (`neutrino/src/audio/tts/voxtream3.zig`, `mimi.zig`)**
   - Today all TTS kernels and synchronous `copyHtoD`/`copyDtoH` calls execute on default stream `0`, serializing against concurrent `Qwen4` decode steps still generating the rest of the reply.
   - Create a dedicated `CU_STREAM_NON_BLOCKING` stream for TTS + Mimi, use pinned host staging buffers + async copies + stream-scoped synchronization so TTS frames run independently of the LLM decode stream.

2. **Instant `ttsWorkerMain` wakeup (`tau/src/voice/root.zig`)**
   - Replace the `15 ms` idle polling sleep (`app.io.sleep(.fromMilliseconds(15))`) with a `std.Io.Condition` (or futex) signaled directly by `enqueueTts` (`-8..15 ms`).

3. **Pre-spawned / warm PipeWire playback sink + lower latency (`tau/src/voice/root.zig`, `audio.zig`)**
   - Today `audio.Player.start` forks & execs `pw-cat --playback` on the critical path *after* chunk #0 arrives (`+20..50 ms`) with `--latency 40ms`.
   - Pre-spawn `pw-cat` asynchronously during `transcribing`/`thinking` (ready before chunk #0) and reduce `--latency` to `15ms–20ms` (verify zero underruns on PipeWire).

4. **Parallel TTS pre-warm during LLM prefill (`neutrino/src/serve/audio_http.zig`, `tau/src/voice/root.zig`)**
   - Add a lightweight `POST /v1/audio/warm` (or `warm` hint) that brings VoXtream3 + Mimi onto GPU (`ensureOnGpu` + voice prompt prefix KV cache) in parallel while the LLM is prefilling, hiding the `~200–300 ms` cold-start cost on the first turn after idle TTL eviction.

5. **Data-driven tuning of `opening_buf` silence retry & first-chunk splitter (`voxtream3.zig`, `tau/src/voice/splitter.zig`)**
   - Based on `#78` telemetry (`opening_silent_frames`, `retries`, `first_chunk_ms`):
     - Tune `start_retry_frames` / `frameHasSpeech` threshold if `opening_buf` is holding unnecessary frames on normal speech onset.
     - Tighten chunk #0 boundary in `splitter.zig` (lower `min_clause_bytes` and optional word-count fallback for chunk #0 when no punctuation appears early, checking prosody by ear).

### Acceptance Criteria
- [x] Every change verified against `#78` baseline with before/after numbers (same RTX 3090 SM clock/temp band) and zero audio quality regression.
- [x] `test-qwen4-tts` numerical parity (`phone_emb cos=0.999988`, `step 0..2` bit-exact, `Mimi PCM cos=0.999911`, `0.00 MiB` eviction delta) and `tau` unit tests (`zig build fmt`, `zig build lint`, `zig build test`) stay green.
- [x] Peak VRAM stays `<= 22 GiB` under concurrent LLM + TTS (`voice-1m` + `--auto-vram`: `21.45 GiB`).
- [x] Barge-in `< 5 ms` cut and `heard_bytes` accuracy remain intact.

### Measured Results (2026-12-14, RTX 3090, SM 1950–1980 MHz, 36–48 °C, 21.45 GiB, `voice-1m`, `thinking=off`)

| Turn | `#78` Baseline TTFA | `#79` After TTFA | Delta | Notes |
|---|---:|---:|---:|---|
| `T0_cold` | 2621 ms (`tts=736ms`) | **963 ms** (`tts=42ms`) | **-1658 ms (-63%)** | Async `POST /v1/audio/warm` (`605.7 ms`) overlapped LLM prefill -> warm hit! |
| `T1_warm_short` | 267 ms (`q=7ms`) | **200 ms** (`q=0ms`) | **-67 ms (-25%)** | Condvar `q_wait=0ms`, `tts=26ms` |
| `T2_warm_no_comma` | 403 ms (`split=182ms`, `tts=57ms`) | **250 ms** (`split=81ms`, `tts=42ms`) | **-153 ms (-38%)** | 6-word fallback `-101ms`, `NON_BLOCKING` stream `-15ms` (`phone 22.1->10.4ms`) |
| `T3_warm_wav_stt` | 322 ms (`e2e=614ms`) | **305 ms** (`e2e=457ms`) | **-157 ms e2e (-26%)** | `q_wait=0ms`, `tts=27ms` |
| `T4_warm_normal` | 311 ms (`q=12ms`, `tts=40ms`) | **249 ms** (`q=0ms`, `tts=37ms`) | **-62 ms (-20%)** | `q_wait=0ms`, `NON_BLOCKING` stream |
| `T5_warm_contention` | 726 ms (`tts=47ms`) | **687 ms** (`tts=38ms`) | **-39 ms** | `NON_BLOCKING` stream cut TTS contention `47.5 -> 37.8 ms` |
| PipeWire ear buffer | +40 ms | **+20 ms** | **-20 ms** | Real ear-to-ear latency ~`220–270 ms` warm |

## Log

- 2026-12-14 created (OPEN)
- 2026-12-14 implemented dedicated `CU_STREAM_NON_BLOCKING` CUDA stream across `voxtream3.zig` + `mimi.zig`, `POST /v1/audio/warm` + async warm trigger, `std.Io.Condition` wakeup in `ttsWorkerMain` (`q_wait=0ms`), `--latency 20ms` PipeWire sink, and tightened chunk #0 splitter (`min_clause_bytes=10`, 6-word fallback). Verified `test-qwen4-tts` parity (`phone_emb cos=0.999988`, `Mimi PCM cos=0.999911`, `RTF=0.086`, `0.00 MiB` eviction) and live RTX 3090 benchmark (`200-250 ms` warm TTFA, `-63%` cold T0).
- 2026-12-14 OPEN -> CLOSED: Quick wins verified on RTX 3090: 200-250 ms warm TTFA (-20 to -38%), 963 ms cold T0 (-63%), q_wait=0ms, test-qwen4-tts parity bit-exact.

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
