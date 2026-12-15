# Qwen4-35B-A3B Experiment Notebook

Chronological record of the Qwen4-35B-A3B (`qwen4exp`, Unsloth `UD-IQ4_XS`)
lots on one RTX 3090 (sm_86, 24 GB, 936 GB/s, <= 22 GiB total card VRAM),
moved out of `docs/STATE.md` (`#56`) so `STATE.md` stays a concise snapshot of
what is true now. Inkling 2 Mini's experiment notebook remains in
`docs/design/architecture.md`.

## Lot 4–5 — Backbone Validation, Native MTP (`blk.40`) & Fusion (2026-12-08)

- 40 backbone layers (`30` Gated DeltaNet with `max_rows`-slot zero-copy
  rollback ring, `1` PLE/Engram on `blk.1` reading Shard 2 from host read-only
  `mmap` with 0 VRAM, `10` QSA with parallel k-pool top-512 indexer, IMRoPE, and
  GQA 8:1 shared-KV FlashDecoding, 4-stream Hyper-Connections, 256+1 Sparse MoE
  with native compact `IQ4_XS`, coalesced SoA `Q4_K`/`Q6_K`, and `Q5_K` kernels
  — 0 bytes overhead vs GGUF) + Head with deterministic on-device `argmax`
  (`top1`), plus native MTP (`blk.40`, `qwen4_mtp`) sharing `token_embd.weight`
  and `output.weight` from the backbone buffer (`+593 MB` own weights, 0 bytes
  duplicated), with `-Dact-bits=8`.
- Peak VRAM: `20,186 MiB` (`max-rows=1`), `20,826 MiB` (`max-rows=2`),
  `20,900 MiB` (`max-rows=3`).
- Single-token decode (`phases_graph`, `-Dact-bits=8`, 669 -> 601 launches):
  `173.9–174.3 tok/s` (`5.7 ms/tok`, ctx ~76, SM 1975 MHz, 38.5 °C, +27.7 % vs
  `llama.cpp` CUDA `136.5 tok/s`); `167.7 tok/s` at ctx ~2180 sparse top-512.
- A1 multi-row weight sharing + A2 sorted MoE expert deduplication + adaptive
  margin-gated `K in {1, 2}` (`top1 - top2 >= 1.5`): `v=7.00 / 8.21 ms` for
  `r=2 / r=3`, `258.3 tok/s` on `tech_en` (+37.8 % vs `llama.cpp` MTP `187.4`),
  `274.0 tok/s` on `long1@2048` sparse recall; `Q4_K + 96k` draft head cut MTP
  draft `668 -> 334 us` (`tech_en 275.2 tok/s`, +46.9 % vs `llama.cpp` MTP).
- `O_DIRECT` + `io_uring` QD=16 (`-Dmtp-ple=direct`): exposed PLE `0.27 ms`,
  `264.0 tok/s` wall on `tech_en`, `245.2 tok/s` 4-prompt mean at 0 GB host page
  cache for the 11.52 GB Shard 2.

### Lot 5-speed (`#13`–`#16`, 671 -> 601 launches/token)

- `#13`: Inline PTX `mathx.fastSigmoid` + branchless `shf.r.wrap.b32` in
  `q6_k.loadWordsAlign2` zeroed `STACK: 64 -> 0` in all `hc_gate_mix` kernels
  (`-136 us` on `r=3`).
- `#14`: Fused `gdn_out_norm_gated` into `gdn_delta_update_sq` `ctaAfter` via
  per-head atomic completion counter (`atom.global.acq_rel.gpu` +
  `ld.global.cg.v4.f32`, `-30` launches, `-64 us` on `r=3`).
- `#15`: Combined `Q4_K + 96k` draft LM head (`334 us`) + prompt-lookup 4-gram
  drafter (`code_zig +4.6 tok/s`).
- `#16`: Multi-row weight-shared `hc_gate_mix` (`-115 us`) + fused
  `ffn_moe_router -> moe_topk (+ dedup)` (`-40` launches, `-64 us`); uncontended
  `r=3` verify dropped `8.180 -> 7.975 ms`. Proved via `nsys` that inside a CUDA
  graph, standalone small kernels (`1.3–3.8 us`) beat persistent grid-barrier
  sequences (`3–4 us`), making atomic last-CTA epilogues the winning primitive on
  sm_86.

### Lot 5-speed2 (2026-12-09)

- Coalesced SoA `IQ4_XS` repacking + dual-load pipelining (`rowPartsXsPair`,
  `REG: 54 -> 52`, `STACK: 0`, 0 extra VRAM, bit-exact).
- SM wave-tail balancing (`moeAndShexpDown` `164` CTAs x 13 warps = 2 CTAs/SM
  exact; `hc_down` `80` CTAs x 13 warps = 1 CTA/SM exact; single-launch QSA
  radix select at `max_ctx <= 32768`).
- Fused `catchup + draft_0` in `MtpHead` (`c = 0.00 ms`) + zero-sync async
  staging (`draft 397.5 -> 305.1 us` with `64k` shortlist).
- Measured at 32k full-VRAM `q8_0` (`-Dmax-rows=4 -Dact-bits=8 -Dmtp-head-q4k=true
  -Dmtp-draft-vocab=65536 -Dkv-q8-0=true -Dmax-ctx=32768`, peak `<= 22,103 MiB`,
  SM 1905–1950 MHz): `long1@256` `323.9 tok/s` (`K=3`) / `343.4 tok/s`
  (`dyn2.5+pl4`), `tech_en 260.5`, `code_zig 251.9`, `story_fr 241.5`.

## Lot 6 — KV Compression, 1M Two-Tier Host KV & Prefix Caching (`#6`–`#12`, `#23`)

- `#6` (`trace-qsa` + `tools/qsa_sim.py`, 24k x 256 trace): 4-token pooled QSA
  has `36.45 %` churn (`2.74` steps persistence), `61.7 %` adjacent-layer
  overlap, `1.83x` `K=3` union amortization, `71–87 %` plain LRU hit rate at
  `12.5–25 %` ctx.
- `#7` (`-Dkv-q8-0=true`): `q8_0` KV (`272 B/head`) + `int8` pooled `idx_k`
  shrunk KV+indexer state `3x` (`32.5 -> 12.0 KiB/tok`). At 32k ctx:
  `long1` ppl `4.9384`, `16/16 top-1`, KL `8.485e-5`, `20,715 MiB`.
- `#8` (`-Dkv-q4-1=true`, SealKV `RHT256 + asymmetric q4_1 blk32 + 16-tok F16
  sink`): `160 B/head` (`3.20x` smaller than F16, `6.25 KiB/tok` -> `6,400 MiB`
  host RAM at `1M` ctx). Zero inner-loop RHT cost (warp butterflies at write and
  reduce). Verified: `long1` ppl `4.9823` (+0.64 % vs F16 `4.9507`), `16/16 top-1`,
  `100 %` verbatim 16,476-tok NIAH recall (`NEUTRINO-SEAL-74921`), `127.0 / 119.6
  / 114.7 tok/s` at `32k / 256k / 512k` (`hot=4096`).
- `#9` & `#23` (`-Dkv-host=true -Dkv-hot-blocks=2048 -Dmax-ctx=1048576`):
  zero-copy `CU_MEMHOSTALLOC_DEVICEMAP` `.kv_full` + 164-CTA grid-stride shared
  `idx_k` score + 64-CTA parallel radix top-512 + GPU 4-way LRU VRAM hot cache.
  100 % bit-exact (`0xc8e95c311558e56e`), `21,105 MiB` VRAM, `116.1 / 105.2 /
  101.7 / 95.1 tok/s` at `32k / 256k / 512k / 1M` (`r=1`).
- `#10`: Offline simulation refuted speculative cross-layer/spatial/MTP prefetch
  (<= +0.5 % hit rate, cache pollution at top-512) while exposing `34.7–87.8 %`
  lock-bailout false PCIe misses in `qsaKvFill`. Lock-free same-step pinned-hit
  fast path + bounded `nanosleep.u32 64` retry cut `128k r=3` `13.55 -> 12.07 ms`
  (`+12.3 %`, bit-exact).
- `#11` (`src/serve/prefix_cache.zig`): exact token-ID radix tree + host-RAM
  GDN/conv checkpoints (`~66.7 MiB`) + CoW delta QSA KV/indexer chains (`0`
  extra VRAM); 100 % bit-exact on 2055-tok sparse & 4096-tok cross-conv, TTFT
  cut `6,124.6 -> 82.3–111.6 ms` (`55–75x`).
- `#12` (mid-context edit repair): measured GDN drift `12–30 %` at `W=512`;
  closed — exact CoW radix cache remains optimal for hybrid GDN+QSA.

## Lot 7–9 — Serving, Continuous Batching, Fork/Merge & Elastic VRAM (`#17`–`#29`)

- `#17`–`#19`, `#21`: Pure-Zig GGUF BPE tokenizer + chat templates, `Qwen4Session`
  + rejection sampler, HTTP/1.1 + SSE server (`/v1/chat/completions`,
  `/v1/completions`, `/v1/models`, `/health`, embedded dark Web UI `GET /`).
- `#24`–`#25` (`-Dmax-slots=8 -Dmax-rows=8`): Paged 64-token KV & `idx_k` +
  8-slot GDN/conv/PLE/sink state (`21,231 MiB` VRAM + `6,400 MiB` host RAM for
  `1M` pooled ctx). `B=1..8` batched decode (`1950 MHz`): `144.3 / 196.9 / 305.1
  / 415.4 tok/s` (`1M` pooled) and `144.6 / 204.9 / 316.0 / 429.0 tok/s` (`32k`
  in-VRAM), 32/32 bit-exact.
- `#26`–`#28`: `ContinuousScheduler` (`PagePool`, `RadixPageCache`, interleaved
  chunked prefill, `swapOut`/resume preemption, dynamic solo MTP switching, Free
  Agent Fork in `<= 338 us` with 0 KV copied, 100 % exact Branch Merge). End-to-end
  HTTP/SSE benchmark (`B=8`): `413.2 tok/s` aggregate decode (`58.9 tok/s`/client),
  abrupt disconnect cleanup in `123.8 ms`.
- `#22` & `#29` (`-Delastic-vram=true`): 120 routed MoE tensors (`16.25 GiB`)
  moved to `160 x 104 MiB` elastic VRAM slabs + pinned zero-copy host mirror
  (`12.7 GB/s`), double-stream async `copy_stream` with 1-step quarantine,
  adaptive `auto` cache (`W-TinyLFU`/`Decay-LFU`/`LRU`/`pinned`), `--auto-vram`
  200 ms watchdog, `tools/neutrino-vram` wrapper, and UI VRAM ceiling slider.
  Hot shrink `-4/-8 GiB` in `51–53 ms`, hot grow back to `100 %` in `691 ms`,
  0 % regression at 100 % residency (`171.0 tok/s`), 32/32 bit-exact.

## Lot 10 — Generic Architecture Refactor (`#30`–`#32`)

- `#30`: `ServeSpec`, auto-derived `Layout.per_slot_states` / `kv_full_buffers`
  / `kv_hot_meta_buffers`, generic `RecurrentSnapshot`, `ElasticExpertPoolFor`,
  `ContinuousSchedulerFor` (0 % PTX change).
- `#31`: Reusable GPU building blocks in `src/blocks/ops/{rope,attn,moe,gdn}.zig`
  (0 % PTX change).
- `#32`: Multi-format chat templates (`chatml`, `llama3`, `gemma`, `mistral`)
  with GGUF auto-detection and anti-injection.

## Lot 11 — Batched Prefill Optimization (`#20`, `#33`–`#39`, `#65`)

- Progression on RTX 3090 (`max_ctx=4096`, `kv=f16`, `act_bits=8`, `1024` / `2048` tok):
  - `#20` (`IMMA.8816`, `r=64 -> 256`): `730 -> 1,786 tok/s` (`kv=q8_0`, 32k).
  - `#33` (`IMMA.16816`, coalesced `Q5_K`): `2,148 tok/s` (`r=256`).
  - `#34` (`IMMA.16832` `Q8_32`, L2 CTA swizzle, Gate/Up warp split, 2-phase BF16
    WY GDN `C=32`): `3,057 tok/s` (`r=256`).
  - `#35` (generic comptime `Register.alias_group`, unlocking `r=512 / 1024`):
    `3,419 tok/s` (`r=512`) / `3,698 tok/s` (`r=1024`, `283 MiB` regs).
  - `#36` (tile-balanced MoE work queue + `HMMA.16816.F16` `qsaFlashDenseTc`):
    `4,030 tok/s` (`r=1024`).
  - `#37` (SMEM atomic MoE grouping, `idx_raw_ring` alignment fix cutting sparse
    KL 4.6–11.6x, 4-warp HC/Q8 split-K, compact 24 KiB `Q5_K` `tile_t=64`):
    `4,528 tok/s` (`r=1024`, `KL=1.073e-5`).
  - `#38` (paired `Q5_K` nibbles, `shexp` `tile_t=64`, float GEMM `tile_t=32`):
    **`4,577–4,591 tok/s`** (`1024` tok, `25.2x` vs `r=1`) and **`4,526–4,530
    tok/s`** (`2048` tok).
  - `#39`: Extended `HMMA` QSA to `kv_q4_1`/`kv_q8_0` + batched `qwen4_mtp_prefill`
    (`2,546 tok/s` live HTTP prefill at 32k ctx + MTP catch-up).
  - `#65`: `Register.max_rows_cap`, `64`-row tiled `qsa_idx_scores` (`-919 MiB`
    VRAM so `full-1m` fits 100 % MoE at `21.56 GiB <= 22 GiB`), and lock-free
    deduplicated per-layer VRAM `qsa_kv_stage` (`40 MiB` = 64k tokens): `full-1m`
    (`kv_host + kv_q4_1 + elastic + 1M`) prefill accelerated **5.6x** (`~480 ->
    2,714 tok/s` @ 32k sparse, `3,702 tok/s` @ 1024 tok).

## Lot 12 — Tool Calling, Metrics, Fast Builds & Review Hardening (2026-12-10..11)

- `#42` & `#62` & `#66`: OpenAI tool calling (`<tool_call>` XML + JSON fallback,
  native control tokens `248058`/`248059`, truncated-call rejection, JSON-object
  `arguments`, schema-aware typing) + `#43` live `/metrics` & `/v1/metrics`.
- `#63`: Reusable ZON build profiles (`profiles/*.zon`, `-Dprofile=<name>`),
  `-Dfast-host=true` (`42 -> 12.8 s` host rebuild), single-backend comptime
  gating, `--ui-dir` live HTML reload.
- Review 2026-12-10 hardening (`#44`–`#53`, `#55`, `#58`–`#61`):
  loopback/CSRF/API-key/415/431/413/timeout/connection-cap guards (`#44`, `#50`,
  `#51`); solo-MTP alignment & stop/error rewind (`#45`, `#46`, `#58`);
  cancel/merge `kv_pos` & page leak fix + Phase 5 GPU regression test (`#47`);
  comptime `alias_group` lifetime verifier (`#49`); `O(n log n)` heap BPE &
  pre-tokenization context cap (`#52`); strict RFC 3629 UTF-8 streaming decoder
  (`#53`); position-keyed SplitMix64 sampler with llama.cpp filter order & exact
  `top_k=0` (`#59`); multi-client bounds & `abi.Step` offset asserts (`#60`);
  HTML escaping, `u64` KV metrics, role/tool validation, OOM page cleanup (`#61`);
  bit-exact pass-size prefill state invariance across `64..1024` (`#55`).

## Lot 13 — Multimodal Engines, L3 Disk Cache, VramArbiter & QA Hardening (2026-12-12..15)

- **Vision (`#67`, `src/vision/`):** Pure-Zig INT8 `RHT128` ViT (`0 -> 454 MiB`,
  `82.5 ms` @ `640x488`, `177.7 ms` @ `1280x720`, `6.14x` vs BF16, `0 MiB` at rest).
- **L3 NVMe KV Disk Cache (`#68`–`#69`):** `.kv_disk_dir` cold store keyed by
  `cache_namespace`, `POST /v1/cache/pin`, `DELETE /v1/cache/namespace/:ns`,
  plus zero-invalidation `allowed_tools` / `tool_mode` sampler masking (`#70`).
- **Native Audio (`#72`–`#74`, `#87`, `#104`–`#105`, `src/audio/`):**
  - Cohere Transcribe 2.0 Nano STT (`Q4_K`, `172 ms` on 11 s audio = `64x RT`, `0 -> ~0.85 GiB`).
  - VoXtream3 + Mimi Streaming TTS (CUDA Graphs, `18.8–32.7 ms` TTFA, `< 5 ms` barge-in, 6-slot style LRU, `0 -> ~0.72–0.94 GiB`).
  - `Qwen-Audio-3.1-Jev-Tiny` (`Q8_0`, `9.7 ms` E2E for EOU/barge-in/mood, `0 -> 800 MiB`).
- **Ephemeral Image Gen / Edit (`#83`, `src/image_gen/`):** `int8_convrot`
  Qwen-Image-2.1 (`3.22 s` warm / `1.81 s` TaylorSeer) & Ideogram 4.6 (`8.02 s`
  TE-hit / `5.28 s` TaylorSeer), stage-by-stage at **`0 MiB`** VRAM at rest.
- **Serving & QA (`#57`, `#81`, `#88`–`#90`, `#103`, `#108`):** `VramArbiter v2`
  (`/v1/vram/{status,budget,policy,workflows}`), `.zon`/`.json` `--config`,
  `NEUTRINO_LOG` structured logging, `voice-1m` profile, 100% Qwen4 kernel audit
  (`#57`), and `tools/qa.py` / `sass_budget.py` / `gpu_sanitizer.py` / `doc_drift.py`.
  See [docs/STATE.md](../STATE.md) for current headline numbers.
