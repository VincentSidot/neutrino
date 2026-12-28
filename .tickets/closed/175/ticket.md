---
id: 175
title: Picture retouch hangs forever and burns a core on any real image, and /v1/vision/score always fails on Qwen4
status: CLOSED
priority: high
area: serve
target: 
created: 2026-12-28
---

## Description

Found on the installed build of `34244d4` (daemon mode, `qwen4-35b-a3b` loaded), with requests sent straight to neutrino. The two bugs are independent. Both break the image director of tau: no retouch, no polish, no objective score.

### 1. `POST /v1/images/edits` never answers when the body is larger than 16 KiB

**Today**: the request hangs forever and its thread spins at 100 % of a core. It keeps spinning after the client has gone, and only a restart of the daemon stops it. Four requests, four cores lost. Nothing is logged. With `"stream": true`, not even the first stage event comes out.

| Request | Body | Result |
|---|---|---|
| edits, 512x512 plain blue PNG | 2 KB | 200 in 4.3 s |
| edits, 512x512 photo | hundreds of KB | hangs |
| edits, 1024x1024 photo, `denoise: 0.3` | about 750 KB | hangs |
| generations, no image | under 1 KB | 200 |

**Cause** (read in the code, and consistent with the table): since #170, `src/serve/image_http.zig:298` calls `transport.findRequestHeader(req, "x-request-id")` **after** the body has been read. The head of the request lives in the 16 KiB `read_buf` of the connection (`src/serve/http.zig:233`), and a larger body has overwritten it by then. The header iterator walks over image bytes and never finds its end.

**Wanted**

- Read `x-request-id` **before** the body, and copy it: the slice points into the same buffer. A stack buffer with a length limit is enough; an identifier that is too long is ignored.
- No handler may read a header after the body. Check every `findRequestHeader` and `iterateHeaders` in `src/serve`, `isTrustedOrigin` style helpers included.
- `findRequestHeader` must not be able to loop forever, whatever the bytes: stop as soon as an iteration does not advance.
- A client that disconnects during an edit frees its thread, as it does for a generation.

**Tests**

- Host test through a real `std.http.Server` and a mock image backend: edit with a 1 MiB body, with and without `x-request-id`, with and without `stream`; the answer comes, and the id received by the `CancelRegistry` is the one sent.
- Same with a body of 16 KiB minus one, 16 KiB, and 16 KiB plus one.
- `POST /v1/cancel` with that id stops an edit whose body is 1 MiB.
- `findRequestHeader` on random bytes always returns.

### 2. `POST /v1/vision/score` always fails on Qwen4 in daemon mode

**Today**: every valid request gets `400 {"error":{"message":"vision scoring failed"}}` at once, and the log says `vision score #N failed: CallbackFailed`. `GET /v1/capabilities` announces `vqa_score: true` and `vqa_score_batch: true`. Chat with the same picture works.

**Cause** (read in the code): `src/serve/vision_http.zig` takes the direct path when `backend.hasScoreVisionHook()`. In daemon mode the backend is `ModelManagerBackend`, whose vtable always has `scoreVision` (`src/serve/model_manager.zig:179`). It then calls the active backend, and only NemoChonk implements that hook. For Qwen4 it is null, so `llm_backend.zig` returns `CallbackFailed`. The path written for Qwen4, just below in the same handler, is never reached.

**Wanted**

- `hasScoreVisionHook()` tells the truth about the model that is **loaded now**, not about the wrapper. With Qwen4 the handler takes its own path again.
- Same check for `scoreVisionBatch` and for every other optional hook that `ModelManagerBackend` always exposes: a missing hook underneath must look missing from above.
- `vqa_score` and `vqa_score_batch` in the capabilities are true only when a request would succeed with the loaded model.
- A server fault answers 5xx, not 400. 400 is for a bad request.

**Tests**

- `ModelManagerBackend` around a backend with the hook, then around one without: `hasScoreVisionHook()` follows, also after a hot swap from one to the other.
- End to end on Qwen4 in daemon mode: one image and two clauses, one true and one false, two scores on the right side of 0.5. Same with a batch of two images.

### Exit criteria

On the installed daemon, `refine_image` and `audit_image` of tau-imagine both succeed on a 1024x1024 picture, and no thread is left running afterwards.

## Log

- 2026-12-28 created (OPEN)
- 2026-12-28 OPEN -> CLOSED: Fixed both serve bugs: (1) image_http copies X-Request-Id via copyRequestHeaderExact before readBodyLimited, findHeaderInBytes/findRequestHeader never walk overwritten read_buf or infinite-loop on random bytes, PeerDisconnectWatcher cancels edits on client TCP close; (2) LlmBackend.OptionalHook + ModelManagerBackend.hasHook dynamically delegate hasScoreVisionHook/hasScoreVisionBatchHook/hasMultimodalPrefill across hot-swaps, truthful capabilities.vision.vqa_score/vqa_score_batch, vision_http returns 500 on backend faults instead of 400. Host TCP tests verified across 16 KiB-1/16 KiB/16 KiB+1/1 MiB edits, /v1/cancel, client disconnect, and ModelManagerBackend hot-swap.

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
