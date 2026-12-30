# State of the engine

The page to read first: what is true **now**, rewritten rather than appended to.
Chronological experiment logs live in `docs/design/architecture.md` (Inkling 2
Mini) and `docs/design/qwen4-notebook.md` (Qwen4-35B-A3B). Last update:
2026-12-30.

## Where the project is

Four LLM architectures, a generic **DFlash-2** block-diffusion speculative
drafter engine, and a full multimodal GPU serving stack run end to end on one
**RTX 3090** (sm_86, 24 GB, 936 GB/s HBM, PCIe Gen3 x16 ~12.7 GB/s,
strict `<= 22 GiB` peak VRAM budget for automated runs) in pure Zig + NVPTX:

1. **Qwen4-35B-A3B (`qwen4exp`, Unsloth `UD-IQ4_XS`, active serving target)**:
   40-layer hybrid GDN (30) + PLE/Engram (1, host `mmap`/`io_uring`) + sparse
   top-512 QSA (10) + 256+1 MoE + native MTP (`blk.40`), continuous batching
   up to `8` concurrent slots and `1M` pooled context (`SealKV q4_1` + 2-tier
   pinned host KV), Elastic MoE VRAM (`--auto-vram`, `--vram-ceiling`),
   multimodal Free Agent Fork & Exact Merge (`/v1/sessions`), batched prefill
   (`r=1024`), L3 NVMe Merkle CoW disk cold store (`--kv-disk-dir`,
   `--kv-disk-max-gib`), cache lifecycle control (`/v1/cache/*`), OpenAI
   HTTP/SSE server with tool calling, zero-invalidation dynamic `allowed_tools`
   / `tool_mode` sampler masking, mid-generation `thinking_budget_tokens` soft
   `</think>` enforcement + optional top-k logit entropy on SSE `usage` (`#110`),
   opt-in training-free LaTER continuous latent-then-explicit reasoning
   (`latent_steps`, `#99`), `--config <path>` (`.zon`/`.json`), embedded Web UI
   (`/`), and live metrics (`/metrics`).
2. **Multimodal Auxiliary GPU Stack (all `0 MiB` VRAM at rest under
   `VramArbiter`)**:
   - **Vision (`--mmproj`, `#67`, `#113`, `#159`, `#208`, `49e6f18`)**: INT8 `RHT128` + `IMMA.16832`
     27L ViT + FP16 `HMMA.16816` FlashAttn + M-RoPE (`6.14×` faster, `-47 %`
     VRAM vs BF16), shared `cuda.transfer.ensureVramRoomWithProbe` across all 4
     vision callers (`encoder`, `pixtral`, `nvdec`, `ofa`) borrowing total
     `need + safety_margin` with live arbiter ceiling sync and HTTP **`507
     vram_too_small`** (`{need_mib, available_mib}`) propagation across
     `/v1/chat/completions`, `/v1/vision/score`, and `/v1/sessions` (`#208`,
     verified live on RTX 3090 `1920–1935 MHz` `62–66 °C` full-card Qwen4
     `22,298 MiB` reading `512×512` & `864×1152` `'Red circle'` + locked-VRAM
     `HTTP 507`), native 1-pass `VQAScore` (`POST /v1/vision/score`,
     shared image KV prefix + direct `"Yes"`/`"No"` logit readout, `0 MiB`
     extra VRAM, advertised via `vision.vqa_score` in `GET /v1/capabilities`),
     and content-addressed host-RAM media handles (`POST /v1/media`,
     `GET|HEAD|DELETE /v1/media/<sha256>`, `neutrino://media/<sha256>` in
     `/v1/chat/completions`, `/v1/sessions`, `/v1/vision/score`, and
     `/v1/images/edits`, advertised via `vision.media_refs` with `0` KV prefix
     invalidation).
   - **STT (`--stt-model`, `#73`)**: Cohere Transcribe 2.0 Nano (`Q4_K`/`Q8_0`,
     24L FastConformer + 4L GQA, `POST /v1/audio/transcriptions`).
   - **Streaming TTS (`--tts-dir`, `#74`, `#80`, `#104`, `#105`, `cbb19fe`)**: VoXtream3 +
     Kyutai Mimi (`Q8_0`/FP16 + `dp4a` + per-frame CUDA Graphs), true word-in /
     frame-out streaming (`POST /v1/audio/speech` & full-duplex
     `/v1/audio/speech/stream`, `/v1/audio/warm`, `< 5 ms` barge-in abort),
     FR/EN IPA tech lexicon + spoken-form normalization (`--tts-lexicon`), and
     6-slot multi-style `.vxp` LRU prefix KV cache (`style`/`speaking_rate`).
   - **Audio Decision (`--jev-model`, `#87`, `2479211`)**:
     `Qwen-Audio-3.1-Jev-Tiny` (`9.7 ms` warm E2E for semantic EOU, barge-in vs
     backchannel, and FR vocal mood via `POST /v1/audio/decide` and
     `/v1/audio/transcriptions?mood=true`).
   - **Ephemeral Image Generation & Editing (`--image-dit` / `--image2-dit` / `.image_models`, `#83`, `#111`, `#112`, `#170`, `#171`, `#172`, `#175`, `#176`, `#177`, `#178`, `#179`, `#180`, `#181`, `#182`, `#183`, `#184`, `#185`, `#186`, `#187`, `#209`)**:
     `int8_convrot` (`groupsize=256`, `IMMA.16832`) + pure INT8 FlashAttn +
     shared `Qwen3-VL 8B` encoder supporting **Qwen-Image-2.1** (official 8-step
     Turbo & 40-step Base schedules, native 2K sizes up to `2752×1536` /
     `4,300,800` px with **streamed & exact progressive-halo banded RGBA VAE**
     peaking at **`1,558–1,619 MiB` VRAM** at `2048×2048`/`2752×1536` — `10.3–10.7×`
     below `16.7 GiB` monolithic — bit-exact **`PSNR 120.00 dB`, `max_err 0.00`**
     vs monolithic / `52.11 dB` vs ComfyUI, double-buffered async stage weight
     streaming, starting-sigma `denoise`, ephemeral ConvRot-space BF16 multi-LoRA
     up to 4 canonically sorted adapters via `--image-loras-dir` /
     `image_loras_dir` with full weight + `max_rank_pad` VRAM accounting, inline
     `<imageN>` prompt splicing & smart `ref_resolution` auto-resize) and
     **Ideogram 4.6** (**streamed & 2D overlapping tiled `Flux.2` VAE with 2-pass
     global `GroupNorm32`** peaking at **`1,272 MiB` VRAM** at
     1K/`2048×2048`/`2752×1536` — `10.2×` below `13 GiB` monolithic —
     **`PSNR 56.43 dB`** vs monolithic at 1K & `66.72 dB` vs ComfyUI at 256,
     13-tap TE + JSON bbox) simultaneously in one server via
     `POST /v1/images/generations`, `/v1/images/edits` (`"model"` selection,
     `"aspect"`/`"tier"` presets, custom `"sigmas"`, **cropped native-resolution
     region edits** (`<= 60 %` box -> padded `>= 1 MP` 16-aligned crop, inward
     latent mask, inward-only adaptive feather + outlier-rejected per-edge border
     color matching; RTX 3090 `1695 MHz` `2528×1696` dusk edit **`14.46 s`**,
     `11,672 MiB` peak delta vs `19.5 GiB` full-frame, **`0` outside pixel diffs**,
     `0.000/255` mean border jump, `2752×1536` scene **`13.43 s`**, full-frame
     `316×212` live previews), single-window multi-seed macro-batching `seeds`/`n`
     in `1..8`, opt-in `"stream": true` **live two-level flushed SSE** via shared
     `SseWriter` across `image_sse` & `vram_events` with pre-lock `stage: "queued"`
     + **per-part real-unit stage progress** (`encode/vae` in `tiles`/`blocks`,
     `encode/text` in `layers` with single `"cached":true` event on hit,
     `denoise/weights` in GPU-completed `MiB` via `uploadFileSpansWithProgressCancel`,
     `decode/vae` per-image `image`/`images` in `tiles`/`blocks`; non-blocking
     `EventFenceTracker` `cuEventQuery` with 0 extra GPU sync, 100 ms throttle,
     retry reset to `done: 0`, cancel in every part with `0 MiB` VRAM leak, and
     0 % slowdown vs non-stream, `#209`: RTX 3090 `1830 MHz` `67 °C`, Qwen2.1
     `1.52 s` stream vs `1.49–1.50 s` plain, Ideogram 4.6 T2I + Edit 1024 Pass 1+2
     `0->8/8` tiles) + `10 s` `: ping` keep-alives + immediate per-image `onImageFn` flushing +
     `0 MiB` VRAM CPU `x0` linear previews `2.50 ms/step` / `0.48 %` Qwen2.1 &
     `6.35 ms/step` / `0.87 %` Ideogram 4.6 with slow-client frame dropping,
     targeted `X-Request-Id` cancel + zero-CPU Linux `PeerDisconnectWatcher`
     cancel on queued/non-stream disconnects, **unified canonical `image_errors`
     mapping** across plain HTTP & SSE with pre-lock header-only image/region/LoRA
     validation (`region_size_mismatch` with `{expected, got}` before any `stage`
     event), **whole-job `VramArbiter.setGrowHold` inhibiting LLM MoE regrowth**
     across all image stages + 1-shot stage-start OOM retry with `+512 MiB`
     headroom & `{stage, need_mib, available_mib}` reporting, **pre-flight
     per-stage VRAM check** returning HTTP **`507 vram_too_small`** with
     `{stage, need_mib, available_mib, max_pixels_now, max_pixels_now_edit, fits}`
     (plus actionable refusal sentence naming the largest 16-aligned `{w, h}`
     with the requested proportions that fits for **this** exact request — or
     `"fits": null` when nothing fits — identical across HTTP JSON and SSE
     `"type": "error"`, `#189`) before step 0, **exact-grid whole-picture edit
     reference sizing** on BOTH Qwen-Image-2.1 and Ideogram 4.6 (`#189`:
     without explicit `ref_resolution`, source 0 is encoded at the exact result
     `(dst_w, dst_h)` when proportions match within 16 px so `max_pixels_now_edit`
     matches actual VRAM and high-res edits keep `0 px` drift: RTX 3090
     `1920 MHz` `68 °C`, Qwen2.1-Turbo `2752×1536` `corr0 0.465 -> 0.9610 @ (0,0)`,
     `2048×1360` `0.4387 -> 0.9852 @ (0,0)`, Ideogram 4.6 `2048×1152`
     `0.5781 -> 0.9922 @ (0,0)`, `1536×2048` photo `0.5228 -> 0.7863 @ (0,0)`,
     refused 1/2/4-source edits re-asked at `fits` pass cleanly, region edits
     unchanged), **decode VRAM wait+retry keeping latents in RAM** without
     re-denoising, cross-model draw lock + `503 gpu_busy retry_after_ms`),
     `GET /v1/images/loras[?model=]` & `/v1/images/loras/<id>/thumbnail` (warm
     `(mtime,size)` metadata cache, sidecar-or-stem `title`, optional
     `trained_as` training name, full `file` path on disk, optional `suggests`
     `{steps, guidance, from}` from `metadata`/`note`/`name` without auto-apply,
     per-family compatibility filtering across `Qwen-Image-2.1` & `Ideogram-4.6`,
     & pre-GPU validation error codes), **runtime ephemeral DiT LoRA + LyCORIS
     LoKr (full-matrix & factorized) on BOTH Qwen-Image-2.1 and Ideogram 4.6**
     (`ditDequantInvConvrot256` + `ditLokrContractAdd`, **0 SASS spills**,
     factorized `T = x @ w2^T` + `w1` contraction without materializing dense
     Kronecker weights; RTX 3090 `1935 MHz` `Realism_Engine_Ideogram_4_6_V1`
     `1.12 GiB` LoKr 1-step parity **`cos 0.999282`** vs ComfyUI golden,
     `strength=0.0` bit-exact, `1024×1024` 12-step `20.35 s` cold, **`0.00 MiB`**
     VRAM leak), **two-pass CFG (`guidance` +
     `negative_prompt`) on Qwen-Image-2.1 Base** (bit-exact at `guidance=1.0`,
     2-pass `v_uncond + g*(v_cond - v_uncond)` with 2-slot `te_cache` and
     mid-2nd-pass cancel; RTX 3090 `1935 MHz` `512×512` 8-step `1,884 ms` g=1.0
     vs `3,005 ms` g=2.5 = `~2.07×` compute/step, `mean_rgb_diff 57.83/255`,
     4-step+LoRA `2,160 ms`, 40-step Base `5,674 ms`, `0 MiB` VRAM leak),
     configurable per-model `steps`/`guidance` limits (`.image_models` in ZON +
     automatic sibling Qwen-Image-2.1 Base registration at `0 MiB` VRAM at rest,
     explicit HTTP 400 with exact bounds, `dicache`/`taylorseer` auto-disabled
     below `10` steps or during CFG, `done` & JSON echo actual `steps` &
     `guidance`), and `GET /v1/capabilities` (`image.step_events`, `previews`,
     `region_edit`, per-model `steps`/`guidance` limits + two-pass cost note,
     `acceleration_min_steps`, and `sizes` incl. live `max_pixels_now`,
     `max_pixels_now_edit` & `presets`).
   - **Native Local RAG (`--embed-model` / `--rerank-model` / `--rag-ttl-s`, `src/rag/`, `#145`)**:
     Shared pure-Zig NVPTX `Qwen3-0.6B` `Q8_0` (`IMMA.16832`, **9 kernels, `0`
     SASS spills**, mmap cold `embed_tokens`, packed variable-length batches)
     powering both OpenAI-compatible `POST /v1/embeddings` (L2-normalized
     `1024`-dim + MRL `dimensions` truncation, mean cosine **`0.99915`** vs
     PyTorch FP32, **`64.54 ms` / `35,451 tok/s`** for 64 chunks = `~1.0 ms`/chunk,
     `579 MiB` active) and `POST /v1/rerank` (`yes`/`no` logit score `0.99998`
     / `0.87565` / `0.00002`, `<= 0.002` diff vs PyTorch FP32, `23.83 ms` for 4
     docs), held at **`0.00 MiB` VRAM at rest** under `VramArbiter` (`.rag_embed`,
     `.rag_rerank`) with live TTL eviction (`21,512 MiB` peak alongside
     NemoChonk-95B) and advertised via `rag: { embeddings, rerank }` in
     `GET /v1/capabilities`.
   - **Fast CPU Indirect Prompt-Injection Guard (`--guard-model`, `src/guard/`, `#142`, `#146`)**:
     Zero-VRAM pure-Zig multithreaded SIMD CPU `DebertaV2ForSequenceClassification`
     (`src/guard/unigram.zig` SentencePiece Unigram Viterbi + **`W8A32`** `Q8_0`
     weights × FP32 activations with 4-token tiled AVX2 FMA + precomputed
     relative-position projections, dynamic `config.json` compatible with
     Apache-2.0 `ProtectAI/deberta-v3-base-prompt-injection-v2` and Meta
     `Llama-Prompt-Guard-2-{22M,86M}`). Verified **`100 %`** prediction &
     token-count parity vs PyTorch FP32 across all 3 models (`0 MiB` VRAM):
     `Llama-Prompt-Guard-2-86M` (`28/28`, `max_prob_diff = 0.0284`, `76.0 ms` avg,
     **`6.2 %` FPR / `0 %` on FR+code** vs ProtectAI v2's `37.5 %` FPR, `75 %`
     recall — now active in live daemon), `ProtectAI v2` (`18/18`,
     `max_prob_diff = 0.0079`, `69.1 ms` avg), and `Llama-Prompt-Guard-2-22M`
     (`28/28`, `max_prob_diff = 0.0048`, `26.9 ms` avg, `25 %` recall). Wired as
     standalone `POST /v1/guard/scan` + advisory `guard_score` signal inside
     `POST /v1/judge`, advertised via `guard: { prompt_injection }` in
     `GET /v1/capabilities`.
3. **NemoChonk-Nano-95B-A7B (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, Mistral
   Large 5 / ML5, `src/nemochonk/`, `#116`, `#121`, `#122`, `#124`–`#132`, `#134`, `#137`–`#140`)**: 40-block hybrid
   architecture (32 GDP `H=3` Householder linear attention + 8 NoPE Sparse MQA
   with DSA Lightning Indexer `topk=2048` + 4 Dense FFN + 28 Shortcut Latent MoE
   with 512 native OCP `MXFP4` experts top-10, 3-stream Wide Residual,
   `clamped_relu2(16.0)`, Tekken v15 `262k` tokenizer, native `mtp_layers.0`
   MTP-3 drafter + `432 MiB` `Q4_0` draft LM head, built-in 30-layer Pixtral
   Vision), backed by the shared `lot19-multi-model-platform` core (`src/blocks/ops/`
   shared NVPTX ops `#124`, `src/engine/hybrid_moe_cache.zig` `#125`, unified
   `src/serve/llm_backend.zig` `#126`, and `src/weights/safetensors_loader.zig`
   multi-threaded SIMD loader `#127` cutting startup from `7.60 s` to **`1.04 s`
   warm / `1.14 s` @ `1M` SealKV**), served live via `neutrino-serve --nemochonk-dir <dir>`
   (OpenAI `/v1/chat/completions` SSE + `image_url`, `[THINK]` `reasoning_content`,
   native Tekken v15 parallel `tool_calls` with v13+/v15 wire format (`[TOOL_CALLS]name[ARGS]{...}` / `[TOOL_RESULTS]text[/TOOL_RESULTS]` without `[CALL_ID]`/`[TOOL_CONTENT]` gated by `config.version`, call-ordered tool results, `[TOOL_CALLS]` ending thinking in `ThinkingBudgetState` + `TekkenToolMask`, v13+ `[ARGS]`-only name close + `{` start guard, `NCKVSCH4` L3 schema bump, `#211`: verified live on RTX 3090 `1935 MHz` `66.3 °C` `nemochonk-nano-95b-a7b-g8i8`, 40 past calls -> 10 answers `T=1.0`, **`17/17` valid, `0` broken calls**, `121.6 tok/s` silent) and shared conversation-unique 9-char alphanumeric API IDs
   (`[0-9A-Za-z]{9}`, `src/tokenizer/tool_call_id.zig`, `#195`: shared across Qwen4/NemoChonk/Glimmer
   + `chat_http.zig` history deduplication keeping unique model-emitted IDs and replacing collisions
   while preserving exact prefix cache hits across 3+ tool turns on all 3 model families),
   `min_p` + `71–88 us` GPU Top-K64 sampling,
   `thinking_budget_tokens` soft `[/THINK]` + SSE top-k entropy + zero-invalidation
   `allowed_tools`/`tool_mode` `#130` + sampler-level `response_format` `json_schema`/`json_object` `#143`
   with **speculative MTP/DFlash + forced single-choice tokens + 3-tier lazy host logits** (`#197`:
   `top1 -> top64 -> per-slot DtoH`, `JsonSchemaMask` stack-copyable `Snapshot`/`allowsToken`/`forcedBytes`/`think_done`,
   NemoChonk `g8i8-heretic` `137.7 tok/s` under JSON schema vs `136.8 tok/s` free = **`100.6 %`** `json == free` bit-exact
   at `T=0`, forced-mask prose prompt `116.4 tok/s` `mtp=16/17`; Qwen4 `solo_mtp` `161.9 tok/s` under JSON schema vs `144.9–161.3 tok/s` free),
   opt-in training-free LaTER `latent_steps` (`src/nemochonk/later.zig`,
   `71 us` GPU Top-K64 + `stepEmbed` + MTP KV sync, `6/6` at `L=8 T=1.0` & `L=16 T=1.6` vs `5/6` base `#133`),
   multi-branch host-RAM `SessionStore` + `1.5 us`
   `/v1/sessions` zero-cost fork/merge `#129`, L3 NVMe `--kv-disk-dir` cold store
   `16.2 ms` / `2.88 GB/s` restart reload `21.4×` faster than re-prefill `#132`,
   **shared fixed rules/tools prefix auto-snapshots & pinned prefix RAM preservation** (`src/nemochonk/serve_prefix.zig`, `src/glimmer/{prefix_cache,serve_adapter}.zig`,
   `flag_shared_prefix` 2-tier LRU, `#196`, `#206`: single-pass split prefill at system+tools boundary `>= 1000` tok with exact MTP bridge,
   `namespace_hash=0`, survives thread deletion & model swaps, obeys `no_disk_cache`; pinned entries are persisted in RAM via unified single-DtoH
   exit snapshot + `live_pinned` pre-overwrite guard + ATEM `<|start|>assistant` rollback so private/deleted threads never wipe a pinned prefix
   and write `0 B` to disk; RTX 3090: NemoChonk `3,887/3,899` cached in `0.26 s` vs `2.21 s` `8.5×` faster + bit-exact `BANANA`,
   Glimmer `4,585/4,604` in `0.35 s` vs `6.02 s` `17.2×` faster; `#206` all 5 pin/private/delete rows 100 % hit on both NemoChonk & Glimmer with `0 B` private disk delta),
   **complete namespace deletion** (`DELETE /v1/cache/namespace/:ns`, `#199`: purges live branch, `prompt_ckpt` `30.2 MiB`,
   L2 RAM, L3 disk, and pinned entries uniformly across NemoChonk/Glimmer/Qwen4 so deleted threads never resurrect or re-archive),
   lock-free `/v1/metrics` `"live"` progress `< 1.7 ms`, **sub-200 ms prefill cancellation & client-disconnect abort** (`POST /v1/cancel`,
   `PeerDisconnectWatcher` in `chat_http.zig`, 25 ms timed `SingleSlotBase.acquireEngineSlot`, intra-chunk layer/sub-batch/per-cold-expert/CPU-pool
   cancel + clean CUDA stream/DSA drain in `prefill.zig`/`prefill_moe.zig`/`cpu_mxfp4_pool.zig`/`glimmer/engine.zig`, Qwen4 auto `prefill_chunk=512`, `#141`, `#204`:
   RTX 3090 `1725 MHz` `67 °C` NemoChonk warm `7.6k` speed unchanged at **`2,208.2 tok/s`**, cancel wait `100/500/1000 ms` = **`112.6 / 2.4 / 40.1 ms`**,
   TCP disconnect = **`1.3 ms`**, cold post-load cancel = **`0.7 ms`** vs `17.2 s`, Glimmer `61.4–69.5 ms`, Qwen4 aborts after 1st chunk, all bit-exact)
   & stateless 1-pass `ephemeral` `POST /v1/judge` (`ALLOW 0.984` / `DENY 0.996`, 0 KV eviction) `#141`,
   multi-image batch `POST /v1/vision/score` under one `VramArbiter` lease `#144`,
   `VramArbiter` `resizeHotSlabs` (backend-aware `min_headroom_mib` + `computeEffectiveResizeSlabs` pre-cap hysteresis + W-TinyLFU score-preserving `ExpertCache.resizeHotSlabs` preventing idle 2 s cache-wipe thrashing, `#210`), dynamic grow-on-demand KV/DSA ↔ MoE slab pool `#140`,
   lazy chunked `cuMemAllocHost` `PinnedHostL2Cache` (`12.54 GB/s` zero-CPU DMA) `#138`,
   `--nemochonk-cold-policy silent|balanced|max`, `--nemochonk-kv-mode auto|f16|q8_0|sealkv_q4_1`):
   - **Decode (`W=1` & Lossless Native MTP, zero-bubble `router_ev` overlap + fused GDP/MQA/MoE Q8 GEMVs `-207` launches/tok `#137` + `PinnedHostL2Cache` `#138`, `4k–32k` F16 KV, `20,884 MiB` VRAM)**:
     - Raw `W=1`: **`82.0–83.6 tok/s`** warm / **`69.4–70.2 tok/s`** cold (`84 %` hit, up from `32.1 tok/s` pre-`#137`, pure GPU **`7.87 ms/tok`**).
     - **MTP-2 / Adaptive MTP (`K in {1..3}`, W-TinyLFU + zero-stall async PCIe swap + pinned `mtp_layers.0`, `80/80` Prose & `128/128` Code bit-exact)**:
       - **`.max`**: **`106.3–123.6 tok/s`** Prose (`93.8–96.4 %` hot hit, `+12.8 %` MTP-3) & **`97.4–110.9 tok/s`** Zig Code (`+14–46 %` domain-switch & warm vs pre-`#137`/`#138`).
       - **`.balanced`** (quiet CPU cores + PCIe split): **`97.1–106.7 tok/s`** Prose (`1.69` CPU cores) / **`91.7–94.8 tok/s`** Code (`2.31` CPU cores).
       - **`.silent`** (`0` CPU workers, 100 % PCIe→GPU via `PinnedHostL2Cache`): **`78.6–91.8 tok/s`** Prose at **`0.25–0.30` CPU core** (**`-47 %` CPU** vs pre-`#138`, `cpu_wait = 0.00 ms`) / **`53.5–66.6 tok/s`** Code (`0.48` core).
   - **Super-Chunk Batched Prefill (`src/nemochonk/{prefill,prefill_moe,prefill_super,prefill_dsa}.zig`, `#134`, `#139`, `#198`, `chunk=4096–8192` sub-batched at `1024` + `IMMA.16832` Q8_0/MXFP4/`g8i8` + 4-slab async PCIe & L2 DMA + batched AVX2 INT8 CPU)**:
     - **Native MXFP4**: **`1,774.5 tok/s`** `SealKV 8k` (`4.62 s`, **`+57.6–62.4 %`** vs `chunk=2048` `1,126 tok/s`),
       **`1,738.6 tok/s`** `SealKV 16k` (`9.42 s`), **`1,759.4 tok/s`** `SealKV 40k` (`23.28 s` vs `36.5 s`,
       `20,805 MiB <= 22 GiB`, **`190.3 ms`** TTFT on `48`-tok agentic delta @ `40k`);
       `KL = 2.08e-5` sparse @ `2112`, `100 %` NIAH, `chunk=2048 == 4096 == 8192` exact top-1, auto-stepdown if VRAM tight.
     - **`g8i8` (`2.0625 bpw`, `g8i8HotW1/W2ImmaKernel` `IMMA.16832`, 0 SASS spills, `compute-sanitizer` memcheck/synccheck/racecheck 0 errors, `#198`, `#205`, `#207`)**:
       RTX 3090 `1710–1815 MHz` `66–69 °C` (`g8i8-heretic`): **`2,166.6 tok/s`** @ `3k` (`1.57 s`, **`4.69×`** vs `462 tok/s`),
       **`2,266.3 tok/s`** @ `9k` (`4.50 s`, **`5.00×`**), **`2,316.4 tok/s`** @ `12k` (`5.85 s`, **`4.89×`**);
       first 3k read after **any** unload/reload (`2.78 / 2.06 / 2.12 s`) or **Qwen4 → NemoChonk swap (`1.92 s`, `1,581 tok/s`, `8.2×` vs `15.8 s`)**
       via RAM-aware selective `adviseDontNeedPreset` + post-load Qwen4 GGUF cache drop + `mincore(2)`-guided multi-threaded `g8i8_prewarm.zig`
       + 4-thread double-buffered VRAM slab pre-fill with immediate atomic slab reservation (`reserveFreeSlab` + `uncommitFreeSlab` rollback + runtime `commitFreeSlabChecked` guard, `#207`, `~7.5k` distinct slabs at load) + SIMD `@Vector(32, u8)` `repackG8i8MatrixToSoa`;
       L3 NemoChonk cache schema bumped to `NCKVSCH3` to reject/delete `.nckv` entries written before `#207`; pre-install known-answer gate `tools/sanity_models.py` passes **3/3** on all 4 models (`g8i8`, `g8i8-heretic`, `qwen4-35b-a3b`, `muse-glimmer-1.5-30b`) + post-cancel 2k-token recall (`7429` @ `1,562.4 tok/s`);
       `chunk=512 == chunk=3100` exact top-1 (`2005 == 2005`), kernel parity `< 1e-4 rel_l2`.
   - **DSA Lightning Indexer + Dynamic Unified `16k -> 1M` KV/MoE Pool (`src/nemochonk/dsa_indexer.zig`, `#140`, auto `SealKV RHT256 + Q4_1 + F32 Sink16` > `64k`)**:
     exact 4-head NoPE `int8` indexer (`score_cos 0.99977–0.99988`, `top2048_recall 99.0–99.7 %`,
     `W1 == W4` bit-exact) + pure-warp Split-K FlashDecoding (`8L` sparse MQA = **`0.486–0.492 ms`**
     at `1M`, `2.2×` faster than `Q8_0`):
     - **Dynamic KV/DSA ↔ MoE pool (`#140`)**: starts at `kv_cap = 16,384` (giving **`4,235` hot slabs** = **`+952..+1,584` extra slabs** at `<= 16k` vs static `1M`!), grows on demand (`16k -> 1M` in **`322.6 ms`**, zero warm-slab wipe inside headroom), and reclaims back to `16k` on `reclaimKvToInitial()` (`PEAK_VRAM = 21,888 MiB <= 22 GiB`).
     - `SealKV-Q4_1` (`160 B/vec` = **`2.81 GiB`** @ `1M`, reclaiming **`+632..696` hot slabs** vs `Q8_0` `4.78 GiB`):
       **`52.4–59.7 tok/s`** (`58.3 tok/s` post-`#140`, `W=1` steady-state @ `1,048,576` tokens, `85–90 %` hot hit, **`21,888 MiB` peak VRAM `<= 22 GiB`**),
       **`KL = 0.001263`** (`+F32 Sink16`) / `0.00279` (`pure Q4_1`), **100 % NIAH (`739184` & post-Sink16 `482917`) + `MTP-2` bit-exact past `2048`**.
   - **Pixtral Vision & Native 1-Pass `VQAScore` (`src/vision/pixtral.zig`, `#128`, `#131`, `0 MiB` VRAM at rest under `VramArbiter`)**:
     double-buffered layer-streamed 30-layer Pixtral ViT + `2×2` `F.unfold` patch merger + `gelu_tanh`
     adapter (`2 × 55.3 MiB` GPU weight slots, `~135 MiB` ephemeral peak VRAM, `0 MiB` VRAM & `0 MiB`
     pinned RAM at rest, `11` NVPTX kernels with `0` register spills, auto-detected from `model_dir`
     in `neutrino-serve`): **`399 ms`** (`336×224`, `384` patches → `96` tokens), **`cos 0.999843`**
     vs PyTorch FP32 (`.q8_tf32`) / `0.9863` (`.q8_imma` via `#124` `ops.imma_gemm`), live OpenAI
     `/v1/chat/completions` `image_url` + MTP-2 decode + 1-pass `POST /v1/vision/score` `VQAScore`
     (`red circle 0.9927`, `yellow square 0.9972`, `green triangle 0.0001`) verified end-to-end (`<= 21.4 GiB` card VRAM),
     plus **prefix-local multimodal KV/GDP/L3 reuse, `role: "tool"` image placement & `128 MiB` host-RAM `VisionEmbdCache`**
     (`src/l3_cache/vision_prefix.zig`, `src/tokenizer/tekken.zig`, `src/glimmer/chat.zig`, `src/serve/{mm_vision,nemochonk_vision}.zig`, shared with Glimmer, `#193`, `#194`:
     `tool` messages emit image grids/placeholders in part order inside `[TOOL_RESULTS]...[TOOL_CONTENT]...[/TOOL_RESULTS]`
     (matching upstream `mistral_common` `InstructTokenizerV15`) and inside `<tool_output>...</tool_output>` (matching Glimmer's GGUF template),
     with strict `ImageCountMismatch` HTTP `400` refusal across Qwen4/NemoChonk/Glimmer so images never silently shift;
     prefixes match the cumulative Wyhash of only the first `k` complete images they hold across live branch,
     prompt checkpoint, L2 `SessionStore`, and L3 `CheckpointStore` while rejecting mid-image cuts and
     same-length image swaps and reading compatible pre-existing `.nckv`/`.glkv` files; only newly added
     images encode on GPU; RTX 3090 `1950 MHz` `61 °C` 3.6k-sys + 2× `512×512` benchmark: adding 2nd image
     **`1.654 s`** (`cached=4342/4745`, `ttft=857.2 ms`, vs `9.8 s` full re-prefill), same-image follow-up
     **`0.530–0.686 s`** (`0 ms` Pixtral, `0 MiB` VRAM borrow), exact `temperature=0` `cached == uncached` parity,
     and 3-turn follow-up after `tool` picture keeping `cached=1614->1640->1656` at `202–359 ms` TTFT).
   - **Correctness & SASS**: `67` NVPTX kernels, **`0` register spills**, `0 B` stack (`LDG.E.128`,
     `IDP.4A`, `IMMA.16832`, fused GDP/MQA/MoE Q8 GEMVs, plus `71.5–84.5 us` 2-stage radix GPU Top-K64); verified against official
     PyTorch BF16+MXFP4 reference (`block_0..39 cos 0.99997..0.99957`,
     `final_norm cos 0.99968`, logits **`KL = 0.001077`** F16 / **`0.001263`** SealKV / `0.00282` Q8_0).
   - **Multi-Slot Decode A/B (`#133` Track 2 — `test-nemochonk-multislot`, NO-GO)**:
     Across 4 unrelated coherent agent prompts (`prose`/`code`/`math`/`sys`, 128 tok/agent,
     RTX 3090 `55–57 °C`, `21,289–21,360 MiB <= 22 GiB`, `4,197` hot slabs), ground-truth
     independent `router_ids[28][10]` traces show only `2.7 %` (`B=2`: `19.46/20` uniq, `6.85` cold/L)
     to `7.9 %` (`B=4`: `36.85/40` uniq, `12.75` cold/L) cross-agent expert overlap (`4.06×` cold CPU
     amplification vs `B=1` `3.14` cold/L). Even under a `0 MiB` extra-slot-VRAM upper bound,
     coherent `B=2` (`41.90 tok/s`, **`-18.9 %`**) and `B=4` (`63.51 tok/s`, **`+22.9 %`**,
     `15.88 tok/s/slot`) both fail the `>= +25 %` GO criterion against alternating sequential
     `B=1 + Adaptive MTP` (`51.69 tok/s` mean: `A1=48.58`, `A2=54.81`, `1.97–2.03 tok/rd`; `80–123 tok/s`
     on longer single-domain turns). Production multi-agent serving keeps `max_slots = 1` +
     Adaptive MTP + zero-VRAM host-RAM CoW `/v1/sessions` fork/merge (`#129`).
4. **Inkling 2 Mini (`-Dtarget-model=inkling2_mini`, original target)**: steps
   1–6 closed (`98 tok/s`, `1.65x llama.cpp`); step 7 has bit-exact multi-row
   passes (`-Dmax-rows=4`) and stand-in draft transactions (`docs/design/step7.md`).
5. **Neutrino Unified AI Daemon (`--daemon <daemon.zon>`, `src/serve/{daemon_config,model_manager}.zig`, `configs/systemd/neutrino.service`, `#147`–`#149`)**:
   native split `daemon.zon` + `models.d/*.zon` per-architecture catalog (`--list-models`,
   default port `13703`) backed by `ModelManagerBackend` with a single shared
   `VramArbiter` + daemon `cuda.Context`, complete live VRAM/RAM accounting &
   zero-alloc transition ring + SSE stream (`GET /v1/vram/status`, `GET /v1/vram/events?after=<seq>`,
   `llm.dense` + LLM host copies, `ram_used_mib`/`other_vram_mib`/`active_model`/`loading_model`,
   `last_used_ms_ago`/`expires_in_ms`, stale elastic & `vision.vit` slot cleanup on unload,
   context-aware daemon `MemInfoHook`, deduplicated shared `image_gen` `cuModule` across `.image_models`
   giving `256–262 MiB` idle `neutrino-serve` VRAM, single-source-of-truth persistent runtime
   `POST /v1/vram/policy` across load/unload/swap/autoload + HTTP `507` pre-unload fit refusal
   across `/health`, `/v1/metrics`, `/v1/capabilities`, `/v1/vram/status`, and live card-derived
   VRAM caps `vram_max = card_total_mib - 512` / `vram_ceiling = card_total_mib - 1024`
   (`23610` / `23098 MiB` on RTX 3090 `24122 MiB`, Qwen4 reaching `160/160` 100 % all-in-VRAM
   `115.4 -> 126.0 -> 128.0 tok/s` `+10.8 %` at `22000/23098/23552`, zero OOM under long-prompt +
   STT/TTS + 1 MP + `2064×2064` stress peaking at `23276`/`23344 MiB < 23610 MiB`, in
   `src/serve/{vram_arbiter,vram_events,vram_types,model_manager}.zig` & `src/cuda/transfer.zig`,
   `#174`, `#190`, `#191`, `#192`), 3-level per-request sampling resolution
   (`HTTP request > preset .zon .sampling/.sampling_thinking/.sampling_non_thinking > model-family × reasoning_effort`
   in `src/serve/sampling_presets.zig`, `#169`, preserving explicit `temperature: 0` greedy fast path)
   published per loaded/unloaded model under `defaults` on `GET /v1/models` (`src/serve/model_defaults.zig`,
   `#173`, zero autoload), strict unload-before-load hot swapping
   (`POST /v1/models/{load,unload}`, `/models/{load,unload}`, inference-only
   `autoload_on_request`, zero autoload on any `GET`), drop-in `alfred`/rofi/waybar
   router endpoints (`GET /models`, wait-free `GET /slots` live prefill/decode progress,
   Prometheus `GET /metrics?autoload=false&model=...` `llamacpp:*` + `neutrino_*` text
   with browser HTML content negotiation), **per-request SSE progress streaming & multi-request
   `GET /v1/metrics` telemetry** (`src/serve/progress.zig`, `#188`: opt-in
   `"stream_options":{"include_progress":true}` on `/v1/chat/completions` & `/v1/completions`
   emitting `choices: []` + `progress: {stage,done,total,unit,cached,elapsed_ms,stage_ms,tps,detail?}`
   across `queued|room|load|restore|vision|prefill|decode|save` — emitted only when each stage runs,
   byte-for-byte unchanged without the option, early-SSE cold model byte-progress & hot-swap `room`,
   `ProgressDropper` + non-blocking `poll(POLLOUT, 0)` + coalescing `Channel` mailbox isolating slow
   readers, `GET /v1/metrics` `"requests"` array + oldest-first `"live"` across Qwen4/Glimmer/NemoChonk),
   Linux `madvise(MADV_DONTNEED)`
   + `posix_fadvise(POSIX_FADV_DONTNEED)` weight page-cache reclamation, and automatic
   `idle_unload_s` LLM release. Verified live on RTX 3090: boots unloaded with all 8
   multimodal auxiliaries ready in **`1.61 s`** (`+263 MiB` shared CUDA ctx, `0 MiB`
   LLM VRAM; CPU Guard `24 ms` & GPU RAG Embeddings live while unloaded), loads
   `NemoChonk-Nano-95B-A7B` in **`1.77 s`** (`21,360 MiB`), hot-loads
   `Qwen4-35B-A3B` in **`5.63 s`** stock / **`5.93 s`** Heretic LoRA (`4.65–4.75×`
   faster vs `26.19–28.2 s` via `MappedHostBuffer` `mmap` + `cuMemHostRegister(DEVICEMAP)`,
   16-thread direct-to-mirror `IQ4_XS`/`Q4_K` unpack, parallel `weights.arena` +
   `requantQ6ToSoaQ4`, and deferred `.thread_local` CUDA graph capture `#155`;
   `19,744–20,309 MiB <= 22 GiB`, `0` PTX diff, `194.0 tok/s` live MTP),
   and unloads in **`< 1.5 s`** back to baseline with **`0 MiB` LLM VRAM / host RAM leak**.

6. **Muse-Glimmer-1.5-30B (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, `src/glimmer/`, `#152`, `#154`, `#157`) & Generic DFlash-2 (`src/dflash/`, `#150`, `#151`, `#154`, `#157`)**:
   4th LLM architecture — 29.6B dense QAT INT4 `Q4_K` Transformer (`52` layers =
   `39` local `SWA-2048` + GPT-J RoPE + `13` global Full NoPE, GQA `16:1`,
   `embed_norm`, QK-Norm `3.87`, sigmoid output gate, sandwich RMSNorm,
   `202k` `o200k` BPE + ATEM multi-recipient reasoning/tool-calling protocol)
   with **41 NVPTX kernels (`0` register spills / `0 B` stack)**, paired with
   the model-agnostic pure-Zig NVPTX **DFlash-2** block-diffusion speculative
   drafter (`src/dflash/`, **23 NVPTX kernels, `0` spills**, Safetensors + GGUF
   loaders, dynamic grouped causal conv, zero-VRAM mmap BF16 SIMD
   `CandidateSelector` + Tree-DFlash2) and daemon preset
   `configs/models.d/30-muse-glimmer.example.zon`:
   - **VRAM & 1M Context (`SealKV-Q4_1` + dynamic pool + host-mmap `token_embd` + `KvSnapshot`)**:
     `host_token_embd = true` saves **`-721 MiB`** VRAM (`14,225.7 MiB` weights,
     `0.00 ms` lookup cost); dynamic `64k -> 1M` `SealKV-Q4_1` Full-KV pool starts
     at **`260.4 MiB`** (`65,536` ctx, **`19,149 MiB`** card VRAM with DFlash-2 /
     **`17,084 MiB`** solo, leaving `4.9 GiB` headroom so full **`1M` SealKV
     (`4.06 GiB`)** fits `<= 22 GiB`!), grows on demand (`64k -> 128k` verified
     at `19,409 MiB`) and reclaims on session reset (`reclaimKvToInitial`);
     host-RAM `KvSnapshot` saves in **`12.7 ms`** and restores in **`21.3 ms`**
     (`89.1 MiB`) with exact post-restore top-1 parity.
   - **Pass-3 Kernel Fusion, `HMMA.16816` FlashAttention, CUDA Graphs & Adaptive DFlash-2 (`test-glimmer`, `test-glimmer-pass3`, `#157`)**:
     - **DFlash-2 acceptance audit**: 9-config ablation proved DFlash-2 math and
       acceptance are already optimal (`3.17` Prose, `3.65` Zig Code, **`5.59 tok/rd`**
       Math Reasoning with `rope_neox=true`, `embed_norm=false`, `mult=1.0`,
       `softcap=null`, `taps=[1,13,25,37,49]`); bottleneck was 100% kernel speed.
     - **`W=1` decode & fusion (`1935–1950 MHz`, `62–64 °C`)**: `LDG.E.128`
       4-superblock/warp `mmvqQ4k` with exact masked `i32` sub-32 reduction +
       fused `Quad` (`Q+K+V+Gate`) + fused `Dual` (`FFN Gate+Up`) + fused 512-thread
       `glimmerPostNormResPreNormQ81` + `.thread_local` CUDA Graph cache
       (`src/glimmer/graph.zig`) lifted steady-state `W=1` from `31.10 ->` **`40.50 tok/s`**
       (`24.69 ms/tok`, **`66.0%` of `936 GB/s` HBM ceiling**, `19.7 ms` = `82.9%` HBM on GEMVs;
       E2E `test-glimmer`: `35.67 tok/s`, LoRA `34.02 tok/s`).
     - **`verify(W=8/16)` & DFlash-2 speedup (shared with `src/dflash/`)**:
       8-warp (`BN=64`, `256` threads, `2×` SM occupancy) pipelined register-direct
       `gemmQ4kImma16DirectCore` with `3 × LDG.E.128` weight loads + 4-`SHFL.BFLY`
       register transpose (`REG:48–61, STACK:0`) + `max_m=8` half-SMEM specialization +
       fused `Dual`/`Triple`/`Quad` + adaptive `W ∈ {8, 16}` (`ServeAdapter.generate`)
       cut `verify W=8` **`57.8 -> 34.25 ms`** (`1.69×`), `verify W=16` **`61.2 -> 43.31 ms`**
       (`1.41×`), and `draft` **`10.1 -> 8.5–9.1 ms`**, lifting lossless `64/64` bit-exact
       DFlash-2 to **`59.85 tok/s` (`1.68×` vs `W=1`)** on Prose (`W=8`, up from `40.83`),
       **`69.90 tok/s`** on Zig Code (`W=8`), and **`105.52 tok/s`** on Math Reasoning (`W=16`)!
     - **`HMMA.16816` GQA-16:1 FlashAttention + `BM=128` L2-Swizzled `Imma64` Prefill**:
       Division-free `glimmerSwaFlashAttnF16` (`REG:128, STACK:0`, `5.5×` faster) +
       `glimmerFullFlashAttnSealQ4` (`RHT128 + Q4_1 + Sink16` Tensor Core attention,
       `REG:158, STACK:0`, `15×` faster) + 8-warp `BM=128, BN=64` L2-swizzled
       `glimmerGemmQ4kImma64` (`Single`/`Dual`/`Quad`, `REG:122–124 <= 128`, `STACK:0`,
       `2×` SM occupancy) boosted `prefill 2048 tok` from **`534.9 -> 902.8–923.6 tok/s`**
       (**`1.73×`**, zero O(N²) dropoff from `256` to `2048` tok: `900.8 / 909.1 / 902.8 tok/s`).
     - **`Qwen4DFlashBridge` (`src/serve/dflash_hooks.zig`, `solo_dflash.zig`, `test-qwen4-dflash`, `#154`)**:
       integrates `incoai/Qwen4-35B-A3B-DFlash2` (`W=8`, pre-layer `[19,23,27,31,35]`
       4-stream mHC mean taps, `0` Qwen4 PTX diff, `64/64` bit-exact parity,
       `1.66–2.74 tok/rd`, `49.9–88.0 tok/s`, `22,446 MiB <= 22 GiB`); on sparse MoE
       (`8/128` Qwen4, `10/128` NemoChonk) native `blk.40` MTP (`194–343 tok/s`) and
       NemoChonk MTP-2/Adaptive (`112–123.6 tok/s`) remain the faster defaults due to
       `W=8` unique-expert amplification (`verify=18.3 ms` vs `W=1` `7.4 ms`).
   - **Muse-Glimmer Vision (`src/vision/glimmer_vision.zig`, `glimmer_vision_kernels.zig`, `#154`)**:
     Ephemeral layer-streamed pure-Zig NVPTX ViT-G/14 (`50` layers, `Q4_1`/`Q8_0`
     `IMMA.16832`, 2D NeoX RoPE `(w+1,h+1)`, window+full attn, `2×2` channel-major
     pixel shuffle, 3-layer `BF16` TF32 projector `6144->4096->4096->6656`, weightless
     `perception_emb_norm`, **11 NVPTX kernels, `0` spills**). Verified E2E in
     `test-glimmer` (`emb_rms = 1.0000`, `224×224 -> 64` visual tokens in `835.9 ms`,
     **`0 MiB` VRAM at rest** under `VramArbiter`, exact `"red"` visual QA answer).
7. **Generic LoRA Adapter Abstraction (`src/weights/lora.zig`, `--lora` / `--lora-scale` / `--lora-mode`, `#153`)**:
   Model-agnostic PEFT (`.safetensors` + `adapter_config.json`, `rslora`,
   `rank_pattern`, `alpha_pattern`) and GGUF LoRA (`general.type == "adapter"`)
   loader with fail-fast `MatchTracker.verifyAllMatched` (`error.UnmatchedLoraTargets`
   on any unmapped tensor) and automatic `.auto` mode selection across all 3
   production LLM architectures:
   - **Qwen4-35B-A3B (`.loadtime` `Q8_0` merge, `0 MiB` extra VRAM, `0 %` overhead)**:
     Automatic GGUF-metadata-driven GDN `ssm_out` input-column transpose
     `(16, 2, 128) -> (2, 16, 128)` yields **100 % bit-identical** weights and
     live GPU greedy outputs between PEFT (`v2/trial-38`) and GGUF LoRA
     (`80/80` matched, `347 ms` parallel merge vs `2.45 s` prior `#155`,
     `scale=0.0` bit-identical to baseline, `21,250 MiB <= 22 GiB`).
   - **NemoChonk-Nano-95B-A7B (`.loadtime` `BF16 -> Q8_0` merge, `0 MiB` extra VRAM, `0 %` overhead)**:
     Online merge inside `PipelinedUploader.uploadQ8` (`53/53` matched, `3.31 s`
     total startup, `21,358 MiB <= 22 GiB`, verified Heretic `r=12` A/B shift).
   - **Muse-Glimmer-1.5-30B (`.runtime` FP16 `RuntimeLoraArena`, `29.7 MiB` VRAM, `< 1.5 %` delta)**:
     Pre-transposed `B^T` + 2 zero-spill NVPTX kernels (`glimmerLoraProjectA`,
     `glimmerLoraAddB`) preserving `Q4_K` QAT calibration (`104/104` matched,
     `W=8`/`W=16` vs `W=1` **`max_abs_diff = 0.000e0`** `16/16` top-1 with LoRA
     active, `23.7–24.7 tok/s`, `17,833 MiB` solo / `19,330 MiB` with DFlash-2,
     dynamic `setLoraScale(0.0)` bit-exact bypass).
8. **Streaming Repetition-Loop Guard & Explicit `stop_reason` Contract (`src/serve/loop_detector.zig`, `#156`)**:
   Zero-allocation hybrid detector (`unique_8gram_ratio` over trailing 256–512
   tokens + exact period lock or `mean_logit_entropy < 0.08` autopilot lock, `0`
   extra D2H on greedy decode, default `loop_detection = true`, default chat
   `max_tokens = 16384`) wired uniformly across Qwen4, NemoChonk, and
   Muse-Glimmer, emitting `choices[0].stop_reason` (`eos` | `stop_sequence` |
   `tool_calls` | `max_tokens` | `repetition_loop` | `cancelled`),
   `usage.thinking_budget_hit`, and `usage.loop_metrics` on SSE & JSON responses.

## Qwen4-35B-A3B

### Speed (RTX 3090, `phases_graph`, `-Dact-bits=8`, SM ~1905–1975 MHz)

| Workload / Mode | Config | Throughput | Latency | Peak VRAM | vs Reference |
|---|---|---|---|---|---|
| Single-token decode (`r=1`, F16 KV) | `p1` (ctx ~76) / `long1` (ctx ~2180) | **`185.6`** / **`167.7 tok/s`** | `5.4` / `6.0 ms` | `20,152 MiB` | **`+28–36 %`** vs `llama.cpp` (`136.5` @ ctx 76) |
| Native MTP (`blk.40`, 32k `q8_0` VRAM) | `r=4`, `Q4_K+64k`, `K in {1..3}` | **`241–261`** (`343.4` `long1@256`) | draft `305 us` | `22,103 MiB` | **`+39–47 %`** vs `llama.cpp` (`187.4` `tech_en`) |
| 1M ctx single-token (`kv_host`) | `kv_q4_1`, `hot=4096` (512k) / `q8_0` (1M) | **`114.7`** (512k) / **`95.1 tok/s`** (1M) | `8.7` / `10.5 ms` | `21,105–21,308 MiB` | — |
| Multi-client continuous batch (`B=1/2/4/8`) | `1M` pooled (`kv_q4_1+host`, `S=8`) | **`144 / 197 / 305 / 415 tok/s`** | `6.9–19.3 ms/step` | `21,231 MiB` | (`429 tok/s` `B=8` @ 32k VRAM) |
| Batched prefill (`r=1024`, F16 KV) | `1024` / `2048` tok (`max_ctx=4096`) | **`4,591`** / **`4,526 tok/s`** | `223` / `453 ms` | `21,081 MiB` | **`25.2x`** vs `r=1` |
| Batched prefill (`full-1m`, `kv_host+q4_1+elastic`, `IMMA.16832` idx) | `8k` / `76k` / `150k` live (`r=1024`) | **`3,066`** / **`2,837`** / **`2,574 tok/s`** | `2.59 s` / `26.7 s` / `58.2 s` | `21,952 MiB` | 100 % NIAH @ 76k & 150k |
| Live `full-1m --auto-vram` serve (`K<=5` + `Q4_K` MTP + MM Radix) | tech / code-edit / vision repeat | **`227.5`** / **`247.1`** / **`225.3 tok/s`** | MM Turn 2 `ttft 124 ms` (`99 %` hit) | `21,904–22,288 MiB` | `100.0%` MoE hit rate |
| Free Agent Fork / Exact Branch Merge | `2055`-tok sparse (`4` forks) + multimodal (`#70`) | fork **`<= 364 us`** (`974 us` MM) | merge `30.6` / `50.0 ms` | `21,351–22,298 MiB` | 10/10 bit-exact + exact M-RoPE |
| Elastic MoE VRAM (`-Delastic-vram=true`) | `160 x 104 MiB` slabs (`--auto-vram`) | **`171.0 tok/s`** @ 100 % | shrink `-4/-8 GiB` in `51 ms` | `12.9–21.3 GiB` | 32/32 bit-exact |

## Multimodal Auxiliary Engines (`VramArbiter`, `0 MiB` VRAM at rest)

All auxiliary GPU models run pure-Zig `sm_86` NVPTX kernels (`0` register spills
verified via `ptxas`), release 100 % of GPU VRAM on eviction (`0.00 MiB` leak),
and coordinate VRAM headroom dynamically with `ElasticExpertPool` via
`VramArbiter` (`src/serve/vram_arbiter.zig`).

| Engine | Model / Precision | Warm Latency / Speed | Resident VRAM (Rest -> Warm) | Parity / Quality |
|---|---|---|---|---|
| **Vision** (`src/vision/`) | `Qwen4 mmproj` INT8 `RHT128` + `IMMA.16832` + FP16 HMMA FA | **`82.5 ms`** (`640×488`, `3.51×`) / **`177.7 ms`** (`1280×720`, **`6.14×`**) | `0 -> 454 MiB` (`-47 %` vs BF16) | `cos 0.996922`, E2E KL **`7.77e-4`**, exact top-1 |
| **Vision** (`src/vision/pixtral.zig`) | `NemoChonk Pixtral` 30L ViT + `2×2` `F.unfold` (`Q8_0` double-buffered layer-streamed, `11` kernels `0` spills) | **`399 ms`** cold (`336×224`, `384p -> 96t`) | `0 -> 135 MiB` (ephemeral, `0 MiB` pinned RAM at rest) | **`cos 0.999843`** vs PyTorch FP32, E2E NemoChonk + HTTP PNG verified |
| **STT** (`src/audio/stt/`) | Cohere Transcribe 2.0 Nano (`Q4_K` / `Q8_0`, 13 kernels) | **`172.0 ms`** (`64× RT`, `Q4_K`) / `195.5 ms` (`56× RT`, `Q8_0`) on 11 s `jfk` | `0 -> ~0.85–1.06 GiB` (TTL) | Exact vs `CrispASR`, `3.95 %` FR WER, `0` silence hallucinations |
| **TTS** (`src/audio/tts/`) | VoXtream3 + Mimi (`Q8_0`/FP16, `dp4a`, per-frame CUDA Graphs, 6-slot style LRU + FR/EN IPA lexicon) | Direct TTFA **`18.8–32.7 ms`**, **`RTF 0.045–0.091`** (`11–22× RT`); live `tau voice` TTFA **`188–229 ms`** | `0 -> ~0.72–0.94 GiB` (`-24 %` via `cbb19fe`, TTL, `0.00 MiB` leak) | `100 %` char-exact FR STT round-trip, Mimi `cos 0.9999`, Graph diff `0.000e0`, `< 5 ms` barge-in |
| **Audio Decide** (`src/audio/jev/`) | `Qwen-Audio-3.1-Jev-Tiny` (`Q8_0`, GPU Whisper mel + 4-slot prefix cache, 15 kernels) | **`9.66 ms`** E2E (`9.48 ms` GPU, **`73×`** vs CPU ONNX) | `0 -> +800 MiB` (`embed_tokens` `508 MiB` host/disk, TTL) | `mel cos 1.000000`, Mood `logits_cos 0.999985`, EOU `-11.47` vs `-11.43` |
| **Image Gen** (`src/image_gen/`) | **Qwen-Image-2.1** Turbo (`int8_convrot` 32L DiT + RGBA VAE + `Qwen3-VL 8B`) | **`3.22 s`** warm (`1024×1024`, 6 steps = **`441–445 ms/step`**, **`214.7 TOPS`** GEMM / **`95.6 TOPS`** FA128 + `510–548 ms` VAE); **`5.44 s`** cold (`4.69 s` TE cache hit; `12.16 GB/s` PCIe; **`~5.2×`** warm vs ComfyUI) | `0 MiB` at rest (ephemeral stage-by-stage; `<= 16 MiB` host TE cache) | RGBA VAE `PSNR 52.11 dB`, E2E `cos 0.9971` / `SSIM 0.958` vs ComfyUI |
| **Image Gen** (`src/image_gen/`) | **Ideogram 4.6** (`int8_convrot` 34L DiT + `Flux.2` VAE + 13-tap `Qwen3-VL 8B`) | **`8.63 s`** cold / **`8.02 s`** TE-hit (`1024×1024`, 12 steps = **`7.48 s`** incl. `8.93 GiB` load / **`~566 ms/step`** compute + `616 ms` TE + **`303.7 ms`** warm / `535 ms` cold VAE; **`1.39–2.37×`** vs ComfyUI `12.02–20.49 s` swap) | `0 MiB` at rest (ComfyUI holds `6.66–21.1 GiB` VRAM) | `FA256 cos 0.999988`, `TE cos 0.999886`, `Flux2 VAE PSNR 66.76 dB`, DiT `cos 0.9994` |

### Precision policy & what "lossless" means (`#54`)

- **What "100 % lossless / bit-exact" means in Qwen4 docs**: speculative decoding
  (native MTP `blk.40` + prompt lookup), multi-row decode (`rows=4`, `B=1..8`),
  2-tier host KV, prefix caching, Free Fork/Merge, and Elastic MoE produce the
  **exact same tokens/logits as neutrino's own single-step decode** under the
  same build flags (`-Dact-bits=8`, KV format). It does **not** mean identical
  to `llama.cpp`'s FP32/F16 reference distribution.
- **Why `-Dact-bits=8` is the Qwen4 serving baseline (`-Dact-bits=16` remains
  default for Inkling)**: `llama.cpp` CUDA itself uses `Q8_1` 8-bit activation
  quantization on `IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`. Measured side by side on the
  RTX 3090 (2026-12-11, `test-qwen4`, `max_ctx=4096`):

| Build (Qwen4-35B-A3B `UD-IQ4_XS`) | `p1` (8 pos) KL mean / top-1 | `long1` (2111 pos) ppl | `long1` sparse (16 pos) KL / top-1 | Decode `ctx ~76` / `~2180` |
|---|---|---|---|---|
| `llama.cpp` CUDA (`cuda_unfused`) | `0` (CPU-vs-CUDA spread `9.912e-3`) | `4.9170` | `0` | `136.5` / — tok/s |
| neutrino `-Dact-bits=16` (F16 KV) | `6.879e-3` (`8/8`) | `4.9640` (`NLL 1.602212`) | `8.102e-5` (`16/16`) | `159.4` / `134.3` tok/s |
| neutrino `-Dact-bits=8` (F16 KV) | `7.625e-3` (`r=1`) / `7.008e-3` (`r=4`) (`8/8`) | `4.9507` (`NLL 1.599529`) | `1.411e-4` (`16/16`) | **`185.6`** / **`152.9–167.7`** tok/s |
| neutrino `-Dact-bits=8` (`kv_q8_0`) | — | `4.9384` | `8.485e-5` (`16/16`) | — / `165.2` tok/s |
| neutrino `-Dact-bits=8` (SealKV `kv_q4_1`) | — | `4.9823` (`+0.64 %` vs F16) | `1.019e-4` (`16/16`) | — (16k NIAH 100 % exact) |

- **Accepted Qwen4 tolerance**: `p1` KL `<= 8e-3` (below `llama.cpp`'s own
  CPU-vs-CUDA spread `9.912e-3`), `8/8` top-1 on `p1`, `16/16` top-1 and sparse
  KL `< 2e-4` on `long1`, and `long1` ppl within `~1.3 %` of `llama.cpp` (`4.95`
  F16 / `4.98` SealKV `q4_1` vs `4.92`). On batched prefill (`#55`), pass sizes
  `64, 128, 256, 512, 1024` are **100 % bit-exact identical to each other** (`0`
  diff bytes across all 40 layers at fixed `qsa_prefill_splits`), with `2112`
  sparse KL `1.073e-5` (`r >= 512`, `splits=2`) / `1.916e-5` (`r < 512`,
  `splits=4`) vs single-step `main_gpu`. Compact MTP draft heads (`Q4_K` /
  `64k`–`96k` shortlist) affect draft acceptance only, never verified output
  tokens.

### How to run Qwen4 & multimodal serve

```sh
# Multimodal voice + vision + Jev + image-gen server (recommended profile):
zig build build-serve -Dprofile=voice-1m -Dstrip=true
./zig-out/bin/neutrino-serve --config ~/.config/neutrino/voice.zon  # template: configs/serve.example.zon

# Text/vision-only 1M context server:
zig build build-serve -Dprofile=full-1m -Dstrip=true
./zig-out/bin/neutrino-serve --port 8081 --auto-vram --kv-disk-dir ~/.cache/neutrino-kv --kv-disk-max-gib 24
# All profiles (`zig build profiles`): full-1m, voice-1m, solo-32k, solo-1m, low-vram-elastic
```

## Inkling 2 Mini (`-Dtarget-model=inkling2_mini`)

Decode of `long1` (1100 tokens, logits read every token, card at rest, 61–67 °C,
SM 1896–1942 MHz, 2026-11-25): **10.15–10.21 ms/tok (~98 tok/s, 46 % of the
216 tok/s HBM floor, 800 launches/tok)** — **1.65x `llama.cpp`** (`96.2–96.6` vs
`58.4 tok/s` at 2048 tokens; `99.2–100.1` vs `59.1–59.2` at 256 tokens).

| Post (`long1` last 32 tok) | Launches | ms | MB read | Floor ms | Of HBM | Above floor |
|---|---|---|---|---|---|---|
| experts (two products) | 96 | 2.73 | 1874 | 2.00 | 73 % | 0.73 |
| projections of attention | 96 | 2.05 | 1385 | 1.48 | 72 % | 0.57 |
| scores and values | 96 | 0.62 | 204 (est.) | 0.22 | 35 % | 0.40 |
| head | 1 | 0.66 | 576 | 0.62 | 94 % | 0.04 |
| levels (everything small) | 511 | 4.05 | 303 | 0.32 | 8 % | 3.72 |
| **token** | **800** | **10.10** | **4342** | **4.64** | **46 %** | **5.46** |

Multi-row (`-Dmax-rows=4`) is bit-exact against single steps; stand-in draft
transactions give `1.37x` at 100 % acceptance and `1.14x` at 68 %. Correctness
(`-Dact-bits=16`): `p1` KL `4.302e-4` (`8/8` top-1, edges match level 0 bit for
bit), `long1` ppl `4.3287` vs `llama.cpp` `4.3302` / `4.3290`, CPU twin bit-exact
against GPU ops and fused plan.

## Correctness

- **Pre-commit gate (`.githooks/pre-commit`)**: blocking **0-error / 0-warning**
  `zig build lint` (`d38cede`), blocking `zig build test`, blocking
  `tools/ticket.py check`, plus advisory `tools/doc_drift.py --staged`.
- **`tools/check.py`** verifies both LLM models against `tests/fingerprints.json`:
  - **Default (`tools/check.py`, or `--model qwen4` / `--model inkling`)**:
    `zig build lint`, `zig build test` (default + `inkling2_mini`),
    `test-qwen4-tokenizer`, Inkling (`test-barrier`, `p1` fused + edges,
    `long1@1100`), and Qwen4 (`qwen4:p1`, `qwen4:rows4`, `qwen4:mtp`).
  - **`--full`**: adds Inkling `long1@2048` + `p1` CPU twin, and Qwen4
    `qwen4:long1` (2112 sparse top-512), `qwen4:prefill` (`r=256`, KL bounds +
    bit-exact pass-size sweep `#55`), and `qwen4:scheduler` (Phases 1–5 `#47`).
  - **`tools/check.py mutate`**: 9 mutations (5 Inkling + 4 Qwen4), all
    verified `CAUGHT`.
- **Multimodal GPU harnesses** (run on demand per subsystem):
  `test-qwen4-vision`, `test-qwen4-stt` (`-Denable-stt=true`), `test-qwen4-tts`
  (`-Denable-tts=true`), `test-jev`, `test-image-gen-lot1`,
  `test-image-gen-vae`, `test-image-gen-dit`, `test-image-gen-e2e`,
  `test-ideogram46`.

## How to work on it

See `AGENTS.md` for all commands, build options, and `profiles/`. Key tools:
- `tools/check.py` (correctness & mutations), `tools/doc_drift.py` (doc/profile/ticket drift),
  `tools/bench.py` (`build`, `ab`, `trace`), `tools/budget.py`,
  `tools/kernels.py` (`occupancy`, `pressure`, `lines`), `tools/ptx_same.py`,
  `tools/ticket.py`.
- Use `-Dfast-host=true` (`8.3 s` host rebuild, GPU kernels stay `.ReleaseFast`),
  `-Dstrip=true` (`23.0 s` ReleaseSafe host rebuild), and `--ui-dir src/serve`
  when iterating on `neutrino-serve` or the Web UI (`#64`).

## Open leads, decisions & known holes

### Open leads (tracked in `.tickets/`)
- **Image Gen performance (`lot15-image-gen-perf`)**: `#85` closed (Tensor Core
  roofline across all 4 hot kernels, `0` spills across all 36 kernels:
  `convrotGemmInt8Imma` `76.4 -> 214.8 TOPS` `2.81×`, `flashAttnInt8Imma128`
  `53.8 -> 88.4 TOPS` `1.64×`, `flashAttnInt8Imma256` `cp.async` V overlap +
  `ldmatrix.x4` `0` spills, `vaeConv2dHmma` `128×128×32` 8-warp `991 -> 552 ms`
  RGBA / `1,415 -> 1,075 ms` Flux2; Qwen-Image-2.1 warm `7.21 -> 3.37 s`),
  `#86` closed (`cuda.transfer.uploadFileSpans` upgraded to async double-buffered
  `2×16 MiB` write-combined `pread + cuMemcpyHtoDAsync` hitting **`12.08 GB/s`**
  = `95%` PCIe Gen3 x16 ceiling, `-49.2%` DiT load `1,183 -> 600.8 ms`, TE
  `1,172 -> 603 ms`; `PromptCondCache` `<= 16 MiB` host RAM `0.0 ms` same-prompt
  TE hit), `#107` closed (100%-exact compute pass 2, `0` spills across all 37
  kernels, `0` Qwen4 PTX diff: BF16 `HMMA.16816` `vaeMidAttn1Head` + 2-pass
  parallel `V4f` `vaeGroupNorm32` cut Flux.2 VAE **`1,082 -> 303.7 ms`** `3.56×`
  `PSNR 66.76 dB` & WanVAE `546 -> 510 ms` / `174 -> 142 ms`; parallel split-S
  `KMean`, 1-pass SMEM `QuantV` with zero-copy `qkv` stride, fused
  `ditQkvRmsRope256`+`QuantQ256`, and `LDG/STG.E.128` 1-pass register-cached
  ConvRot/SwiGLU/Residual cut Ideogram 4.6 DiT `7,970 -> 7,482 ms` (`8.63 s`
  cold / `8.02 s` TE-hit) & Qwen-Image-2.1 warm `3.37 -> 3.22 s` (`441 ms/step`,
  FA128 `95.6 TOPS`; 80 KiB dyn-SMEM FA256 rejected at `+267 ms` due to
  `2 -> 1 CTA/SM` occupancy drop), and `#95` closed (opt-in training-free
  TaylorSeer velocity forecasting in `src/image_gen/taylorseer.zig`, `0 MiB`
  extra VRAM, `< 0.3 ms` CPU, wired into `Ideogram46Dit`, `QwenImage21Dit`,
  `pipeline.zig`, and `/v1/images/{generations,edits}`; 3090 `1024×1024`
  Ideogram 4.6 12-step `balanced` `8/12` steps **`5,279–5,284 ms`** = **`1.43×`**
  cold / `1.50×` compute at `SSIM 0.943–0.950` / `PSNR 28.1–28.9 dB` vs
  `0.9597` exact-vs-exact baseline, `fast` `7/12` steps **`4,760 ms`** =
  **`1.59×`** cold / `1.71×` compute at `SSIM 0.929`, `9/12` steps `SSIM 0.985`
  / `PSNR 36.16 dB`; Qwen-Image-2.1 Turbo 6-step `4/6` steps **`1,813 ms`**
  warm DiT = **`1.50×`** at `lat_cos 0.99688`, `5/6` steps `2,260 ms` =
  `1.20×` at `lat_cos 0.99818`; Qwen-Image-2.1 Base 28-step (`shift=3.0`)
  `12/28` steps **`5,340 ms`** = **`2.30×`** (`SSIM 0.9683`, `PSNR 29.70 dB`)
  and `o1_s4` `10/28` steps **`4,501 ms`** = **`2.73×`** (`SSIM 0.9521`,
  `PSNR 28.01 dB`, `+2.35 dB` over naive reuse); output velocity beat
  block-residual on Rectified Flow, `0.00 MiB` leak), and `#96` closed
  (opt-in DiCache shallow-layer probe in `src/image_gen/dicache.zig`,
  `<= 64 KiB` `< 50 us` probe DtoH, `0 MiB` extra VRAM; 3090 Ideogram 4.6
  Multi-Ref Edit `balanced` **`5,951 ms`** = **`1.26×`** at `SSIM 0.9495` /
  `PSNR 27.57 dB`, beating static TaylorSeer by `+4.53 dB` / `+0.058` SSIM;
  T2I `balanced` `1.18×` / `fast` `1.41×`, `0.00 MiB` leak).
- **Serving architecture & runtime hardening (`lot16-*`)**: `#89` (`cuda/transfer.zig`,
  `scheduler.zig`/`http.zig` split), `#92` (hot-path DS: `sampler` SIMD+min-heap
  `11.1×` / `1.65×` live `top_k=0` decode, BPE `u64` `3.29×`/`14.9 M tok/s`,
  `RadixPageCache` SoA `578×` ns-evict / `75×` leaf-evict, `ElasticMoE` lazy
  decay+bitsets `3.44×`, `hub` `0`-alloc byte ring `9.0×`), `#77` (allocator
  pass: 64B-aligned single-slab `RecurrentSnapshot`, `StackFallback` 0-alloc SSE/health/error,
  per-request HTTP `ArenaAllocator`, `JevEngine` reusable `call_arena`, `Voxtream3Tts`
  retained `state_counter`), and `#90` (`src/kernels/prim.zig` shared across all 5 auxiliary GPU engines
  with 0 Qwen4 PTX diff, `build.zig` `1,033 -> 267 L` via `build/{profiles,nvptx,harnesses,audio}.zig`,
  `voxtream3.zig` `3,412 -> 2,173 L` + `voxtream3_ops.zig` verified on 3090 `test-qwen4-tts`), `#81`
  (`neutrino-serve` CLI & `.zon`/`.json` config consolidation, elastic `auto_vram` default-on when
  compiled, `--log-level` hook, and strict upfront `config.validate()`), and `#103`
  (zero-alloc stack `[1024]u8` `std_options.logFn` in `src/serve/log.zig` with runtime
  `NEUTRINO_LOG`/`--log-level` per-scope filtering and `std.log.scoped` across all serving/auxiliary
  subsystems, `0` residual runtime `std.debug.print`), and `#91` (generic `Session(Spec)` /
  `DefaultSession` driven by `ServeSpec`, zero model-name leaks outside `models/`/`blocks/`,
  leak-checked CPU unit tests on `layout.zig` & `jev/engine.zig`), and `#108`
  (QA hardening: expanded `zlinter` rules + custom `no_debug_print` / `no_host_global_vars`,
  `std.testing.fuzz` + `checkAllAllocationFailures` + steady-state 0-alloc tests across
  `weights`/`vision`/`audio`/`tokenizer`/`serve`, `tools/gpu_sanitizer.py` passing all 4
  `compute-sanitizer` tools with 0 errors on `gpu-levels`, `tools/sass_budget.py` 0-spill/0-stack
  gate, `tools/py_lint.py`, and tiered `zig build qa` / `qa-full` + `.githooks/pre-push`), and
  `#88` (`VramArbiter v2` sovereign atomic orchestrator: GDSF cascade, EWMA Markov predictor,
  `/v1/vram/{status,policy,workflows}`, dedicated `copy_stream` `DmaWorker` in `vram_dma_worker.zig`,
  non-reentrant `preloadCallback` hooks on STT/TTS/Jev; 3090 `test-jev` async preload `96.54 -> 23.03 ms`
  `4.19×`, `2.4 µs` trigger, `0.00 MiB` leak) closed.
- **Voice UX & Live Vision (`lot14-voice`)**: `#104` (FR/EN IPA tech lexicon,
  spoken-form normalization, word-level code-switching & per-row `lang_id`),
  `#105` (6-slot multi-style `.vxp` LRU prefix cache, `voice:style` resolution
  + prosodic presets, `/v1/audio/speech{,/stream}` `style`/`speaking_rate` API,
  `make_vxp.py --styles`; `test-qwen4-tts` TTFA `18.8 ms`, `RTF 0.045`, `0.00 MiB`
  leak), `#109` (VoXtream3 streaming parity & polish: fixed `SpeakingRateState`
  overwriting style `cfg_gamma`, expanded streaming `phone_former` lookahead
  `+8 -> +28` + opening-silence retry/trim + query params, separated
  `shift_temperature`, direct FR elision phonemes `l'`/`d'`/`qu'` + `-ing`
  stoplist & acronym lexicon, click-free `Pcm16WireEncoder` 5 ms fade-in/out +
  soft-knee limiter, trailing silence trim in `make_vxp.py`; 3090 `test-qwen4-tts`
  `0.000e0` graph diff, warm TTFA `20.7 ms`, `RTF 0.048`, `0.00 MiB` leak), and
  `#82` (GA102 live vision pipeline at `0 MiB` at rest: pure-Zig
  `dlopen` NVDEC `libnvcuvid` + Ampere OFA v5.0 `libnvidia-opticalflow` +
  zero-alloc 28px-aligned `MotionGate` + fused NV12/RGB8 bilinear+ROI kernels
  at `37`/`32` regs `0` spills; 3090 `test-qwen4-vision`: 6/6 bit-exact
  `0.000e0`, OFA static `0.35 px -> skip` / moving `4.78 px -> encode_full`,
  `0.00 MiB` leak) closed. Open: `#106` next-gen TTS research.
- **Research & multi-arch**: `#94` (CASE MoE skipping in `case_skip.zig` +
  elastic `moe.zig`, `0` default PTX diff, `0` spills: 3090 50% Elastic VRAM
  `37.5 -> 47.6 tok/s` `1.27×` / **`62.4 tok/s`** **`1.67×`** with L2 scale
  skipping only `2.06%` cold PCIe experts, `0` hot skipped, `32/32` bit-exact
  when disabled), `#100` (MoE-SpAc speculative activation-utility prefetch &
  eviction shielding in `moe_spac.zig` + `elastic_moe.zig`, 100% bit-exact:
  3090 50% Elastic VRAM `56.8` `wtinylfu` / `96.0` `auto` -> **`142.6 tok/s`**
  **`2.51×`** / `97.95%` hit rate / `96.3%` prefetch precision; 25% VRAM
  `61.2 -> 83.4 tok/s` `1.36×`, `64/64` bit-exact), `#97` (Twig parallel tree
  GDN + QSA mask in `twig.zig`, `40` regs `0` spills, `84×` less state
  `3.75 MiB`: 3090 `1.49e-8` parity, `N=8` verify `32.52 us` + commit
  `7.30 us` = `1.19 ms` est / 30L), `#102` (EVICT exact MoE-aware draft tree
  pruning in `evict.zig`, `7.67 us/call` 0-alloc DFS: 3090 `1.49e-8` parity,
  GPU GDN verify `32.56 -> 16.48 us` `1.98×`, `1,840 -> 560` experts `1.66×`
  @ 100% VRAM & `496` cold PCIe experts avoided `15.45×` @ 50% Elastic VRAM),
  `#98` (GateSight DeltaNet-gate-guided 2-tier KV eviction in `gatesight.zig`,
  `0` PTX diff: 3090 `long1` `21,120` real QSA accesses bit-exact `KL 6.15e-5`,
  hot-pool hit rate `15.2% -> 30.3%` `2.00×` @ 36% hot & `15.5% -> 33.9%`
  `2.19×` @ 48% hot; 76k/150k NIAH sim `2.12–2.26×` / 100% needle retention),
  and `#93` (host-only opt-in ASD regret-gated suffix reuse in `asd.zig`, `0`
  kernel changes, `0` overhead via `shouldReadLogits`, `128/128` bit-exact at
  `eps=0.0`; Qwen4 `blk.40` `K=1..3` already hits `0.94` strict acceptance),
  `#99` (training-free LaTER continuous latent-then-explicit reasoning in
  `src/serve/later.zig` + `scheduler.zig`, `0` kernel edits / `0` PTX diff /
  `0` overhead at rest; 3090 Qwen4-35B-A3B + MTP `k=1` sanity 8/8 `diff=+0`;
  interleaved 24-problem Olympiad A/B `LaTER-16` `23/24` `+4.1 pp` / `-18.3%`
  total steps / `-20.1%` explicit tokens / **`-20.4%` wall-clock `3724 -> 2965 ms`**
  = **`1.26×`**, `LaTER-32-sharp` `k=8, T=0.6` **`24/24` `100%`** / `-15.8%`
  steps / `-15.5%` wall-clock), and `#101` (Bevy RTX 3090 headroom study closed
  NO-GO/deferred: `1.45–1.9×` projected ceiling at `50%` MoE VRAM `B=4` does
  not justify dismantling 1-launch 40L `phases_graph` into 80 sub-graphs + 40
  host syncs/step on a 24 GiB single-user card; follow-up fix landed in
  `src/serve/elastic_cache_tracker.zig`: replaced static `resident_frac >= 0.70`
  in `Policy.auto` with a dynamic 32-token ROI + hit-rate controller
  (`wtinylfu` <-> `decay_lfu` <-> `pinned`) + exact DMA-queued promotion
  accounting, lifting 50% Elastic MoE VRAM decode on 3090 `--no-mtp` by
  **`1.48–2.31×`** vs old `auto`: `B=1` `44.5 -> 102.6 tok/s`, domain-shift
  `47.3 -> 78.3 tok/s`, `B=4 hetero` `67.5 -> 100.0 tok/s` beating `pinned`
  `95.0`, `B=4 ToT` `87.7 -> 147.6 tok/s`), and **`#117`** (Hybrid GPU Hot-Cache
  + CPU AVX2 Cold-Expert MoE Engine in `src/serve/cpu_moe_pool.zig` +
  `src/blocks/ops/moe.zig` + `src/blocks/qwen4/moe.zig`, `--hybrid-cpu-moe` /
  `--hybrid-cpu-threads`, zero CUDA Graph break via 128 KiB `DEVICEMAP|PORTABLE`
  pinned mailbox `st.release.sys.global`/`ld.acquire.sys.global`, `0` default PTX
  diff, `0` spills, `0%` idle CPU via 50 ms auto-park; RTX 3090 `1935 MHz` /
  `63.4 °C` + i9-9900KF 7 workers: 0%-VRAM all-CPU logit check `top1` exact match
  `KL = 1.566e-3`; ABBA vs Zero-Copy PCIe Gen3: **0% VRAM `20.4 -> 43.7 tok/s`
  (`2.14×`, `32.0 GB/s` DDR4 = `73%` ceiling, `48/48` bit-exact)**, **25% VRAM
  `89.8 -> 122.0 tok/s` (`1.36×`, `29.8 GB/s`, `48/48` bit-exact)**, **50% VRAM
  `100.1 -> 117.3 tok/s` (`1.17×`, `30.1 GB/s`)**, `B=4` 25% VRAM
  `19.4 -> 22.6 tok/s` (`1.16×`); includes 256-bit AVX2 `MXFP4` kernel ready for
  `#116` NemoChonk) closed. Open: `#116` NemoChonk-Nano-95B-A7B (`#118`–`#120`
  R&D), `#106` next-gen TTS eval, `#84` dLLM, `#114` NVPTX image decision engine,
  `#40` Pascal `sm_61`, `#41` Blackwell `sm_120`.

### Decisions
- **Megakernel (Inkling & Qwen4)**: not pursued — on sm_86 inside a CUDA graph,
  standalone small kernels (`1.3–3.8 us`) and atomic last-CTA epilogues beat
  grid-barrier sequences (`3–4 us`).
- **Qwen4 precision policy (`#54`)**: `-Dact-bits=8` is the serving baseline
  (matches `llama.cpp` `Q8_1` path, better `long1` ppl than `act-bits=16`,
  `+16 %` decode & `4.6k tok/s` prefill); `-Dact-bits=16` remains default for
  Inkling.
- **Auxiliary GPU residency (`#72`)**: every non-LLM engine (Vision, STT, TTS,
  Jev-Tiny, Image Gen) keeps **`0 MiB` VRAM at rest** and allocates/evicts via
  `VramArbiter` (`--vram-ceiling`, idle TTL, or ephemeral stage-by-stage drop).
- **NemoChonk multi-slot decode (`#133` Track 2)**: **NO-GO** — concurrent
  unrelated agents amplify cold CPU MXFP4 experts nearly linearly (`3.14 -> 6.85
  -> 12.75` unique cold/L across `B=1/2/4`), so `B=2` (`-18.9 %`) and even the
  0-VRAM-penalty `B=4` upper bound (`+22.9 %`, `15.88 tok/s/slot`) miss the
  `>= +25 %` threshold vs `Seq B=1 + Adaptive MTP` (`51.69 tok/s` mixed /
  `106–123 tok/s` warm); keep `max_slots=1` + Adaptive MTP + `#129` CoW branch
  fork/merge on NemoChonk and use 100%-resident Qwen4-35B (`305 tok/s` @ `B=4`)
  for concurrent multi-slot batching.

- **Cross-model centralization wave (`#161`–`#167`, `2026-12-25`)**: unified
  L3 NVMe KV cold cache across Qwen4/NemoChonk/Glimmer in `src/l3_cache/`
  (unblocking `#160` AEAD encryption), shared serving hooks/trackers/LaTER in
  `src/dflash/serve_hooks.zig` + `src/serve/backend_drivers.zig`, unified BPE
  core & UTF-8 `StreamDecoder` (`src/tokenizer/{bpe_core,utf8}.zig`), unified
  `solo_spec.zig` + `dflash/sampling.zig` (fixing stochastic drift in
  `solo_dflash.zig`), shared ZON/JSON config I/O (`src/serve/config_io.zig`),
  replaced the last duplicate GGUF parser (`audio/jev/gguf.zig` ->
  `weights.gguf`) + centralized `src/weights/mmap.zig`, and extracted shared
  AVX2 SIMD primitives (`src/quant/avx2.zig`) + NemoChonk prefill/ops splits
  bringing all host files cleanly under the `1,500 L` QA ceiling (`0`
  violations, `0` PTX diff).

### Known holes
- **Qwen4 kernel audit (`#57`)**: **closed** (`2026-12-15`, 100% line-by-line audit across 26 files / 18,053 lines; fixed missing `.memory = true` clobbers on `bar.sync`/`atom.global.acq_rel`, `qsaKvFill` solo `live >= 5` off-by-one guard, `ctx.zig` `stateRows()`, `prim.floatGemv` `u64` offset, `ops/attn` `align(2)`, and `ple.zig` `io_uring` CQE drain; full Inkling + Qwen4 `tools/check.py` green). Remaining minor notes tracked in `#57`: dead `moeTopKWarp` cleanup, `moe_exp_active` explicit width, and `gdnDeltaUpdateSq` distinct-slot-per-row invariant in multi-client mode.
- **Inkling grid barrier**: verified by stress test and `barrier-fence` mutation,
  not yet converted to PTX `acq_rel.gpu` release/acquire with explicit memory
  clobbers.
- **Perplexity coverage**: measured on `long1` (2111 positions) for both models;
  not yet automated across multiple diverse corpora.
