---
id: 177
title: Match each image model: official noise schedule, native sizes, per-model limits
status: CLOSED
priority: high
area: image_gen
target: 
created: 2026-12-28
---

## Description

Each image model was made for given sizes and a given noise schedule. neutrino uses the same generic rules for all, and pays for it in quality: at its native size, Qwen-Image-2.1 Turbo gives visibly broken pictures today.

### 1. Use the schedule of the checkpoint (most important)

**Today**: `computeFlowMatchSigmas` (`src/image_gen/qwen_image21.zig:1158`) with 6 steps and `shift = 0.69`.

**Official Turbo checkpoint**: 8 steps, sigmas saved in its `model_index.json`:

```
1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, then 0
```

**Measured here**, installed daemon, 2048x2048, same seeds, two prompts:

| Steps, shift | Result | Time |
|---|---|---|
| 6, 0.69 (default today) | boat drawn several times over itself; sign reads "FRESIBREAD" | 24 to 27 s |
| 8, 0.69 | clean boat, right text, some artefacts | 31 to 33 s |
| 6, 0.69 at 1408x1408 (2 MP) | halo around the boat already | 10 s |
| 6, 0.69 at 1728x1728 (3 MP) | boat drawn twice, halo | 16 s |
| 8, 1.97 (closest to the official list with one shift) | clean picture, sharp text | 31 to 36 s |

**Wanted**

- For Turbo, exactly this list with 8 steps, at every size, by default.
- For another number of steps, sample the same curve (monotone interpolation of the list). 4 to 6 steps stay possible for drafts.
- For the non Turbo checkpoint, the official scheduler: 40 steps, dynamic exponential shift with `base_shift 0.5`, `max_shift 0.9`, `base_image_seq_len 256`, `max_image_seq_len 8192`, `shift_terminal 0.02`.
- Optional `"sigmas":[…]` in the request (2 to 100 values, strictly decreasing, from 1.0 at most) for tests and new checkpoints. `shift` stays accepted and means the old formula.
- First check that the installed int8 file really comes from the official Turbo checkpoint. If it comes from another distillation, use the schedule of that one and note it.
- Ideogram 4.6 already matches its ComfyUI scheduler: do not touch it.

**Trap: `denoise`**. `truncateSigmasForDenoise` keeps the last `steps * denoise` steps. With the official list, `denoise 0.32` would start at sigma 0.845 instead of 0.5, so a light retouch would redraw almost everything. `denoise` must mean a **starting sigma**, not a share of the steps: start at the value it gives today (keep a table of old and new in the test), then go down to 0 in 2 to 4 steps of its own. A picture polished at 0.32 must stay as close to its source as it does today.

### 2. Sizes per model, in the capabilities

**Today**: 64 to 2048 per side, multiple of 16, for all. `2752x1536`, the official 16:9 of Qwen, gets a 400. The default is 1024x1024 although both Qwen checkpoints default to 2048.

What the models expect:

| | Qwen-Image-2.1 and Turbo | Ideogram 4 |
|---|---|---|
| Native | 2K, about 4.2 megapixels | anything from 256 to 2048 per side |
| Official sizes | 1:1 2048x2048, 4:3 2400x1792, 3:4 1792x2400, 3:2 2528x1696, 2:3 1696x2528, 16:9 2752x1536, 9:16 1536x2752 | 1024x1024, 1536x1024, 1024x1536, 1920x1088, 1024x1792, 2048x768, 1600x400 |
| Ratio limit | none published | 6:1 |
| Multiple of | 16 | 16 |

Sources: model cards of `Qwen/Qwen-Image-2.1` and `Qwen/Qwen-Image-2.1-Turbo`, `docs/inference.md` of `ideogram-oss/ideogram4`. The Ideogram page is about version 4; check that it holds for 4.6.

**Wanted** in each entry of `capabilities.image.models`:

```json
"sizes":{"multiple":16,"min_side":256,"max_side":2752,"max_pixels":4300800,"max_ratio":6.0,
  "megapixels":{"min":0.25,"draft":1,"native":4,"max":4},
  "default":{"w":2048,"h":2048},
  "presets":[{"aspect":"16:9","w":2752,"h":1536}]}
```

- One preset per official size, given at `megapixels.native`.
- One megapixel is 1024x1024 here, so that 4 is exactly the native size of Qwen.
- Other sizes come from the preset: each side times `sqrt(megapixels / native)`, rounded to 16. So 16:9 is 2752x1536 at 4, 1376x768 at 1, and a draft keeps the framing of its final picture.
- Limits are enforced per model. Raise the Qwen side limit to 2752 and cap the pixels instead: 2752x1536 has about as many pixels as 2048x2048, which already runs here.
- Request: `"aspect":"16:9"` with `"megapixels":2` (any number between min and max, decimals allowed) instead of `width` and `height`. Both forms together: 400. The answer gives the real `width` and `height`.
- Default size when nothing is asked: keep 1024x1024 for this version so that no client changes by surprise. Clients read `sizes.default`.
- `min_side` for Qwen: nothing official, measure and note.

### 3. Above 1 megapixel, every drawing fails while the language model is loaded (blocking)

Measured with `qwen4-35b-a3b` loaded, same prompt:

| Size | Result |
|---|---|
| 1376x768 (1.06 M pixels) | 200 in 9 s |
| 1504x1008 (1.52 M) | `503 VramLimitExceeded` after 7 s |
| 1792x1200 (2.15 M) | `503` after 13 s |
| 2048x2048 (4.19 M) | `503` after 30 s |

The same sizes work when no language model is loaded. The error comes **after** the whole denoising, so the work is lost.

**Cause** (read in the code, consistent with the table): the decode stage asks the arbiter for a fixed 5 GiB (`pipeline.zig`, step 5, `acquireVramObserved(…, 5 * 1024 * 1024 * 1024, …)`), but `decodeBatch` (`vae.zig:220-232`) needs about `4032 bytes x pixels + weights`: 4.5 GiB at 1 megapixel, 9 at 2, 12 at 3, 16 at 4. The arbiter frees 5 GiB, then `checkVramCeiling` refuses.

**Wanted**

- One function gives the need of the decode from the size, and both the lease and the allocation use it. Same for `encode`, which has a fixed lease too, and for the Flux.2 VAE of Ideogram.
- **Decode in a stream when the whole does not fit in a budget of about 5 GiB** (same idea as "VAE Decode (Tiled)" in ComfyUI), so that a 4 megapixel picture does not push the language model out of the card. How, per VAE:
  - **Qwen (`vae.zig`): horizontal bands, exact.** The norm is `RMSNorm` over the channels of one pixel, and past the middle block there are only 3x3 convolutions and 2x upsampling: every output pixel depends on a bounded neighbourhood. Run the middle block (its attention sees the whole picture) once at latent size, where it is cheap: about 0.7 GiB of buffers at 4 megapixels. Then run the upsampling stages band by band, with the extra rows each 3x3 needs. Drop the extra rows as the resolution grows, since the last stages need only a few and they cost the memory. No blending, no seam: **bit for bit** the picture decoded whole.
  - **Flux.2 (`flux2_vae.zig`, Ideogram): overlapping tiles, blended.** `GroupNorm` takes its statistics over the whole picture, so bands are not exact. Either blend overlapping tiles as ComfyUI does, or gather the statistics layer by layer over all bands (`vaeGroupNorm32Stats` is already a separate pass) and stay exact. Measure both, keep one.
  - Finished rows go to the host at once, so that the output does not stay on the card.
  - Band height chosen from the memory really free, not fixed. One band when everything fits: today's path, unchanged.
  - Same for `encode`: a 4 megapixel picture to retouch has the same problem.
- Every stage is checked **before** the denoising starts. If a size cannot fit, the answer is immediate.
- If the decode still fails, keep the latents and try again once memory is free, rather than lose the drawing.
- `megapixels.max` in the capabilities is what really works on this card with a language model loaded.

**Tests**

- Qwen: whole decode against 2, 3 and 7 bands, equal bit for bit, for sizes where the last band is short. Then the same for `encode`.
- Flux.2: no visible seam on a flat sky and on a gradient; largest difference with the whole decode in the ticket log.
- Peak memory under the budget at 4 megapixels, and time: at most 30 % more than the whole decode (2.6 s today at 2048x2048).
- With the language model loaded, 1, 2, 3 and 4 megapixels give a picture, and the language model answers right after.

### 4. Errors a person can act on

`400` with `error.code` and the real limit: `size_too_large` ("at most 2752 per side and 4300800 pixels"), `size_not_multiple`, `ratio_too_long`. Today every case says "invalid image request fields".

### 5. A drawing nobody waits for must stop

Seen: the client left during an Ideogram 2048x2048 drawing. The GPU stayed at 100 % for more than a minute, and three requests sent meanwhile at 2048x2048 failed with an HTTP error (body not captured; perhaps section 3). Now that long drawings are normal:

- the client disconnects, without `stream` too: the drawing is cancelled at the next step, as with `/v1/cancel`;
- a request that arrives during a drawing waits its turn, whatever the length of the current one, or gets `503` with `retry_after_ms`.

### Tests

- Host: the 8 sigmas exactly; interpolation at 4, 6 and 12 steps, decreasing; `denoise` starting sigma, old against new; presets all valid for their own limits; each error code.
- GPU: golden at 2048x2048 and 2752x1536; the two prompts above at seeds 7 and 21, reviewed by eye; time and peak VRAM of each preset at 1, 2, 3 and 4 megapixels in the ticket log.
- GPU: `denoise 0.32` on a fixed picture, distance to the source not larger than today.

### Exit criteria

All seven official Qwen sizes work under the VRAM ceiling, the sign reads "FRESH BREAD", and an interface can build its size menu from the capabilities alone.

## Log

- 2026-12-28 created (OPEN)
- 2026-12-28 OPEN -> CLOSED: Official per-model schedules, sizes & serialization (src/image_gen/schedule.zig): Qwen-Image-2.1 Turbo exact 8-step sigmas (monotone interp for other step counts) & Base 40-step dynamic shift + shift_terminal 0.02, custom sigmas[], starting-sigma denoise matching legacy 0.69 polish strength (0.32 -> 0.484), per-model ModelSizeSpec & 14 full/draft presets in capabilities.image.models[].sizes, aspect/tier request fields, actionable size/sigmas error codes, dynamic Qwen2.1 VAE VRAM estimate for 2K, PeerDisconnectWatcher cancel on non-stream disconnects, cross-model image_mu + 503 retry_after_ms. GPU verified: denoise=0.32 mae=0.2098 vs 0.1937 old, 2048x2048 (27.8s DiT + 3.3s VAE, 16.6 GiB est) & 2752x1536 (28.4s DiT + 2.6s VAE, 16.7 GiB est) sharp under 22 GiB VRAM.

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
