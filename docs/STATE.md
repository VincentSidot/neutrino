# State of the engine

The page to read first. `docs/design/architecture.md` is the notebook: every
experiment in order, with its numbers. This page is what is true now, and it
is rewritten, not appended to. Last update: 2026-12-11.

## Where the project is

**Second model live (roadmap step 8): Qwen4-35B-A3B (`qwen4exp`, Unsloth
`UD-IQ4_XS`)** is end-to-end validated and optimized (`phases_graph`) on the
RTX 3090 (see `docs/models/qwen4-35b-a3b.md`), while **Inkling 2 Mini** stays
intact as an explicit build target (`-Dtarget-model=inkling2_mini`,
`test-inkling`).

- **Qwen4-35B-A3B (`test-qwen4` & `test-qwen4-mtp`, 2026-12-08, Lot 5)**: 40
  backbone layers (`30` Gated DeltaNet with `max_rows`-slot zero-copy rollback
  ring, `1` PLE/Engram on `blk.1` reading Shard 2 from host read-only `mmap`
  with 0 VRAM, `10` QSA with parallel k-pool top-512 indexer, IMRoPE, and GQA
  8:1 shared-KV FlashDecoding, 4-stream Hyper-Connections, 256+1 Sparse MoE with
  native compact `IQ4_XS`, coalesced SoA `Q4_K`/`Q6_K`, and `Q5_K` kernels — 0
  bytes overhead vs GGUF) + Head with deterministic on-device `argmax` (`top1`),
  plus **native MTP (`blk.40`, `qwen4_mtp`)** sharing `token_embd.weight` and
  `output.weight` from the backbone buffer (`+593 MB` own weights, 0 bytes
  duplicated), with configurable 8-bit `Q8_1`-style activations (`-Dact-bits=8`,
  default `16` so Inkling fingerprints stay untouched).
  - Peak VRAM: **20,186 MiB (19.71 GiB)** single-token (`max-rows=1`),
    **20,826 MiB (20.34 GiB)** with native MTP `K=1` (`max-rows=2`),
    **20,900 MiB (20.41 GiB)** with native MTP `K=1..2` (`max-rows=3`) — all
    comfortably below the 22 GiB card limit.
  - Correctness (`-Dact-bits=8`):
    - `p1` (8 positions vs `llama.cpp` `cuda_unfused`): **8/8 top-1**, KL mean
      **`7.008e-3`** (max `1.940e-2`, well below `llama.cpp` CPU-vs-CUDA spread
      `9.912e-3`).
    - `long1` (2112 positions, exercising sparse top-512 QSA at `pos >= 2048`):
      perplexity **4.9507** (`mean NLL 1.599529`) vs `llama.cpp` **4.9170**;
      last 16 sparse positions (`2096..2111`): **16/16 top-1**, KL mean
      **`9.040e-5`**, max `4.610e-4`.
    - Multi-row (`-Dmax-rows=4`) & native MTP (`test-qwen4-mtp`): **100 %
      bit-exact** across 2112 sparse positions (528 4-row passes) and **100 %
      lossless** greedy token sequence across `K=1, 2, 3` on `p1`, `long1@256`,
      and `long1@2048`.
  - Optimized speed (`phases_graph`, `-Dact-bits=8`):
    - Single-token (`max-rows=1`, **669 launches/token**, **678 stages**):
      - Short context (`p1`, ctx ~76): **173.9–174.3 tok/s** (`5.7 ms/tok`, SM
        1975 MHz, 38.5 °C, **52 % of HBM ceiling**) — **+27.7 % faster than
        `llama.cpp` CUDA** (`136.5 tok/s`, SM 1986 MHz, 37.8 °C).
      - Long context (`long1`, ctx ~2180, sparse top-512 active): **167.7 tok/s**
        (`6.0 ms/tok`, SM 1970 MHz, 40.9 °C, **50 % of HBM ceiling**).
    - **Native MTP (`blk.40`, `test-qwen4-mtp`, 100 % lossless)**:
      - Optimal policy across 4 diverse workloads (`tech_en`, `code_zig`,
        `story_fr`, `long1@256`, 192 gen tokens each): **`-Dmax-rows=3` with
        adaptive `K ∈ {1, 2}` gated on `top1 − top2` logit margin `≥ 1.5`**
        (computed at zero extra cost inside `argmaxPhases`), plus A1 multi-row
        weight sharing (`ple_key`, `ple_value`, `qsa_idx_q_raw`, 4-warp
        coalesced `LDG.128` `ffn_moe_router`, `LDG.128` `logits_argmax_part`)
        and A2 multi-row MoE expert deduplication (sorted dedup fused into
        `moe_topk`, 1× shared expert + deduplicated `IQ4_XS` `gate_up` and
        `Q4_K` `down`: **`v=7.00 / 8.21 ms`** for `r=2 / r=3` = `1.17× / 1.37×`
        of `rows=1`, `-440 / -770 µs` vs baseline; mean **`240.5` wall /
        `240.8` GPU tok/s**, peak `20,900 MiB`, SM 1912 MHz, 57.4 °C):
        - `tech_en` (same prompt as `llama.cpp` MTP `187.4 tok/s`):
          **`258.3 tok/s`** GPU (`257.9` wall; **+37.8 % faster than
          `llama.cpp` MTP**; `d1=89%`, `d2=68%`).
        - `code_zig`: **`252.9 tok/s`** GPU (`254.3 tok/s` at `m≥2.5`;
          `d1=84%`, `d2=68%`).
        - `story_fr`: **`224.6 tok/s`** GPU (`224.3` wall; `d1=67%`, `d2=58%`).
        - `long1@256`: **`227.5 tok/s`** GPU (`227.2` wall; `d1=71%`,
          `d2=61%`); `long1@2048` sparse recall: **`274.0 tok/s`** (`K=2`,
          `d1=d2=100%`).
      - MTP draft step (`MtpPrep + blk.40 + MtpHead + argmax`): **668 µs**
        (`Q6_K` full vocab, `+0 MiB`), **519 µs** (`-Dmtp-head-q4k=true`
        full-vocab `Q4_K`, `+272 MiB` → `21,172 MiB`, zero language bias:
        mean **`247.0 tok/s`** GPU, `tech_en 268.6`, `story_fr 232.9`), or
        **378 µs** (`-Dmtp-draft-vocab=98304` 96k prefix, `+0 MiB` →
        `20,900 MiB`: mean **`254.2 tok/s`** GPU, **`tech_en 275.2 tok/s`** =
        **+46.9 % vs `llama.cpp` MTP**, `code_zig 269.6`, `story_fr 238.1`,
        `long1@256 233.9`, SM 1934 MHz, 45.9 °C); no-head KV catch-up:
        **163–165 µs** (`r=1`), **203–206 µs** (`r=2`); CPU PLE gather
        overlapped with GPU MTP drafts (2/3 hidden): `mmap` exposed PLE
        **`0.00 ms`** (`99.95 %` wall/GPU), optional `MADV_WILLNEED`
        (`-Dmtp-ple=prefetch`), and **0-RAM NVMe `O_DIRECT` + `io_uring`
        QD=16** (`-Dmtp-ple=direct`: exposed PLE **`0.27 ms`**, **`264.0 tok/s`**
        wall on `tech_en`, **`245.2 tok/s`** 4-prompt wall mean at 0 GB host
        page cache for the 11.52 GB Shard 2, SM 1927 MHz, 56.8 °C).
      - **Lot 5-speed (`#13`–`#16`, 671 → 601 launches/token, -70 launches)**:
        - `#13`: Inline PTX `mathx.fastSigmoid` (`ex2.approx.ftz` + `rcp.approx.ftz`)
          eliminating ABI `CALL`/`RET` in hot kernels + branchless `shf.r.wrap.b32`
          in `q6_k.loadWordsAlign2` zeroing `STACK: 64 → 0` (`0 LDL/STL`) in all
          6 `hc_gate_mix` kernels (`2344 → 848` insns, `REG: 48 → 44`; `ffn_moe_shexp_down`
          `2040 → 1120` insns, `-136 µs` on `r=3`, `p1 KL` improved `8.513e-3 → 7.008e-3`).
        - `#14`: Fused `gdn_out_norm_gated` into `gdn_delta_update_sq` `ctaAfter`
          via per-head atomic completion counter (`gdn_head_done`, single
          `MEMBAR.ALL.GPU` cumulative `atom.global.acq_rel.gpu` + `ld.global.cg.v4.f32`,
          preserving 1024-CTA HBM bandwidth; `-30` launches, `REG: 54`, `STACK: 0`,
          `-64 µs` on `r=3`).
        - `#15`: Combined `Q4_K + 96k` draft LM head (`-Dmtp-head-q4k=true -Dmtp-draft-vocab=98304`:
          `+117 MB` vs `+272 MiB` full vocab, draft cut **2.0×** `668 → 334 µs`),
          plus lossless CPU prompt-lookup 4-gram drafter (`dyn2.5+pl4`: `code_zig
          +4.6 tok/s` vs `dyn m>=2.5`, `d=0.46 ms`).
        - `#16`: Multi-row weight-shared `hc_gate_mix` (`3×` less HBM traffic on
          `up_field` = `-275 MB` across 80 calls/pass, `REG: 47`, `STACK: 0`,
          `-115 µs` total on `r=3`) + fused `ffn_moe_router → moe_topk (+ dedup)`
          via last-CTA atomic epilogue (`-40` launches, `REG: 44`, `STACK: 0`,
          `-64 µs` on `r=3`). Uncontended `r=3` verify (`nsys` `min`, SM 1925 MHz)
          dropped **`8.180 → 7.975 ms`** (**first sub-8 ms 3-token verify**;
          `catchup(r=1)` `194 → 174 µs`). Also proved via `nsys` that inside a
          CUDA graph, standalone small kernels (`1.3–3.8 µs`) beat persistent
          grid-barrier sequences (`3–4 µs` barrier overhead), so atomic
          last-CTA epilogues are the winning fusion primitive on sm_86.
      - **Lot 5-speed2 (100 % lossless decode sprint toward 300+ tok/s, 2026-12-09)**:
        - **Coalesced SoA `IQ4_XS` repacking + dual-load pipelining**
          (`src/quant/iq4.zig`, `src/quant/root.zig`, `src/quant/unpack.zig`,
          `src/blocks/qwen4/prefill.zig`, `0` extra VRAM, 100 % bit-exact):
          repacks `IQ4_XS` rows into contiguous `qs` (`[0..128*B)`, 16-byte
          aligned for `LDG.E.128` on even-`B` rows) + contiguous 8-byte
          `headers` (`[128*B..136*B)`), with `rowPartsXsPair` issuing both
          `gate` and `up` loads together (`REG: 54 → 52`, `STACK: 0`).
        - **SM wave-tail balancing & HC parallelization** (`src/blocks/qwen4/layer.zig`):
          `moeAndShexpDown` switched from `256` CTAs (`10` SMs doing `32` rows vs
          `72` doing `24`) to **`164` CTAs × 13 warps** (`2` CTAs/SM exact, `25`
          vs `24` rows/SM, `-36 %` SMEM staging L2 traffic, `REG: 54 → 52`);
          `hc_down` balanced from `260` CTAs (`4` warps) to **`80` CTAs × 13 warps**
          (`1` CTA/SM exact, `3.25×` less SMEM staging); `hc_gate_mix` `prepareAfter`
          parallelized across `max_rows * 16` lanes (`REG: 47 → 44`); QSA radix
          selector gated to single-launch `qsaIdxSelectRadix` when `max_ctx <= 32768`
          (`-20` launches at 32k).
        - **Fused `catchup + draft_0` in `MtpHead` + zero-sync async staging**
          (`src/blocks/qwen4/layer.zig`, `src/blocks/qwen4/root.zig`,
          `src/engine/root.zig`, `tests/qwen4_mtp.zig`, `src/serve/session.zig`):
          `MtpHead` reads `res_hc[b.step().rows - 1]` so deferred MTP KV catch-up
          and `draft_0` execute in **one single `blk.40` pass** (`c = 0.00 ms` across
          all MTP policies, `-1` full 600 MB `blk.40` weight read per step);
          `Engine.setStepAsync` / `setRowsAsync` / `writeRowsAsync` + async D2H in
          `readInts` remove ~10 synchronous `stream.synchronize()` stalls per step.
        - **Measured on RTX 3090 (`-Dmax-rows=4 -Dact-bits=8 -Dmtp-head-q4k=true -Dmtp-draft-vocab=65536 -Dkv-q8-0=true -Dmax-ctx=32768`, 100 % lossless, peak `22,061–22,103 MiB < 22 GiB`, SM 1905–1950 MHz, 62–70 °C)**:
          - MTP draft latency (`r=1`): **`397.5 → 305.1 µs`** (`-92.4 µs`).
          - `long1@256`: **`323.9 tok/s`** (`gpu 327.4`, `K=3` pure MTP, `commit=3.71`),
            **`319.4 tok/s`** (`dyn m>=1.5`, `98.9 %` acc), **`343.4 tok/s`** (`gpu 343.8`,
            `2.30×`, `dyn2.5+pl4`) — matching custom-quant `LlamAmpere` (`343 tok/s`) on
            standard `UD-IQ4_XS` GGUF at 32k VRAM context with zero lossy requant.
          - `tech_en`: **`260.5 tok/s`** (`dyn m>=2.5`, `d3=83%`); `code_zig`:
            **`251.9 tok/s`** (`dyn m>=2.5/3.5`); `story_fr`: **`241.5 tok/s`**
            (`dyn m>=3.5`, `d3=80%`).
          - Same optimizations at `-Dmax-rows=3 -Dmtp-draft-vocab=98304`:
            `tech_en K=2` **`245.0 → 259.8 tok/s`**, `code_zig K=2` **`226.4 → 250.9 tok/s`**,
            `story_fr dyn2.5` **`227.6 → 232.5 tok/s`**, `long1@256 K=2` **`298.1 tok/s`**,
            `dyn2.5+pl4` **`312.2 tok/s`**.
      - vs `llama.cpp` CUDA native MTP (`llama-cli --spec-type draft-mtp`, SM
        1960 MHz, 46 °C, `20,810 MiB`): `163.3 tok/s` (`K=1`), `187.4 tok/s`
        (`K=2`).
  - **OpenAI-compatible HTTP/SSE server (`lot7-serve`, `#17`–`#19`, 2026-12-09)**:
    - Pure-Zig GGUF BPE tokenizer + Qwen4 chat template (`src/tokenizer/root.zig`,
      100 % bit-exact against `llama.cpp` on `p1` and 2112-token `long1`,
      anti-injection `allow_special = false` on message bodies, `StreamDecoder`).
    - Stateful `Qwen4Session` + `Sampler` (`src/serve/session.zig`,
      `src/serve/sampler.zig`): greedy 0-copy `top1` MTP fast path + exact
      point-mass speculative rejection sampling (`temperature > 0`, `top_p`,
      `top_k`) + `<think>`/`</think>` split into `reasoning_content` vs `content`.
    - HTTP/1.1 + SSE server (`src/serve/http.zig`, `src/serve/main.zig`,
      `src/serve/ui.html`, `zig build serve -Dmax-rows=4 -Dprefill-rows=64 -Dact-bits=8 -Dmtp-head-q4k=true -Dmtp-draft-vocab=65536 -Dkv-q8-0=true -Dmax-ctx=32768`):
      `GET /` (zero-dependency `llama.cpp`-style dark Web UI with multi-chat
      `localStorage` sidebar, Edit & Re-send, `.md`/`.json` export, live `/health`
      VRAM/ctx pills, collapsible `reasoning_content`, XSS-safe GFM Markdown +
      tables + code copy, SSE prefill+decode timings + MTP acceptance, system
      prompt presets & stop sequences; defaults `max_tokens=10240`,
      `reasoning_effort=high`), `GET /health`, `GET /v1/models`,
      `POST /v1/chat/completions` (streaming SSE & JSON + streaming `stop`
      sequences), `POST /v1/completions`, `OPTIONS *` CORS, default port `8081`.
      Live-verified on RTX 3090 (`-Dmax-rows=4 -Dprefill-rows=1024 -Dact-bits=8
      -Dmtp-head-q4k=true -Dmtp-draft-vocab=65536 -Dkv-q4-1=true -Dmax-ctx=32768`,
      power-of-two CUDA graph ladder `1024→512→256→128→64→32` in `session.zig` &
      `scheduler.zig`, `HMMA` QSA for `kv_q4_1`/`kv_q8_0`, and batched `qwen4_mtp_prefill`
      `r=256`): **`21,914 / 24,122 MiB` (`21.40 GiB <= 22 GiB`)** at **32k ctx** +
      MTP + **`r=1024` prefill**: **`2,545.8 tok/s` live HTTP prefill** (`2,006`
      prompt tokens in `788.0 ms` TTFT incl. `kv_q4_1` + full batched MTP catch-up +
      tokenization + PLE gather, **3.76×** vs `r=64` `677 tok/s`).
  - **8-bit QSA KV + `idx_k` ring (`lot6-kv`, `#7`, 2026-12-09)**:
    - Rollback-safe power-of-2 ring (`idxRawRing >= 16`, 8 KiB fixed) for raw
      indexer keys in all modes (100 % bit-exact on F16: `p1` KL `7.008e-3`,
      `8/8 top-1`, `173.9 tok/s`).
    - Opt-in `-Dkv-q8-0=true` + `-Dmax-ctx=N` (`src/blocks/qwen4/layer.zig`):
      stores QSA K/V in 16-byte-aligned `q8_0` (`272 B/head`, `256 x i8 + 8 x f16`
      scales, warp-butterfly `warpMax` quantize, `qsa_flash_split` 4.25 KiB SMEM
      with `REG: 64`, `STACK: 0`) and pooled indexer keys in `int8 + f32` scale
      (`33 B/tok/layer`), shrinking total KV+indexer state **3×** (`32.5 → 12.0 KiB/tok`
      across 11 QSA layers).
    - Validated at **`max-ctx=32768`** (`-Dmax-rows=3 -Dact-bits=8 -Dkv-q8-0=true`):
      - `long1` (2112 tokens, sparse top-512 active): perplexity **`4.9384`**
        (closer to `llama.cpp` `4.9170` than F16 `4.9507`), last 16 sparse
        positions **`16/16 top-1`**, KL mean **`8.485e-5`** (`max 5.610e-4`),
        peak VRAM **`20,715 MiB` (20.23 GiB)**, `165.2 tok/s` at ctx ~2180.
      - Native MTP (`test-qwen4-mtp`, `Q4_K+96k`, `long1@256`): **100 % lossless**,
        peak VRAM **`21,431 MiB` (20.93 GiB < 22 GiB)** with **32k context**
        100 % in VRAM, **`252.1 tok/s`** wall (`253.9` GPU, `dyn m>=1.5`),
        MTP draft **`329.7 µs`**.
  - **Fast batched prefill (`lot7-prefill`, `#20`, 2026-12-09)**:
    - Pure-Zig Tensor Core **`IMMA.8816.S8.S8`** (`src/blocks/qwen4/prefill.zig`,
      `src/models/qwen4_prefill.zig`, `-Dprefill-rows=256`, `prefill_regs=187 MiB`)
      sharing weights and KV/GDN state with the decode engine
      (`Engine.initSharedAll`, `STACK: 0` across all hot GEMM/MoE/QSA/GDN kernels):
      - Coalesced 128-byte cache-line `LDG.E.128` + XOR-swizzled bank-conflict-free
        warp SMEM in `moePrefillGateUp` (`IQ4_XS`, 4 warps/CTA, preloaded coalesced
        block headers via `shfl.sync.idx`: **`27.6 → 10.2 ms` @ r=64 = ~938 GB/s
        effective GDDR6X ceiling**, `tile_t=16` at `r>=128`, `REG: 63, STACK: 0`),
        `moePrefillDown` (`Q4_K`, `REG: 48, STACK: 0`), and `linear_attn_out` /
        `attn_output` (`Q8_0`, `tile_t=64`, `REG: 60, STACK: 0`).
      - L2-vs-HBM regime split in `prefillGemm` & `prefillSplitKQ8Gemm` (grid-parallel
        token tiles for L2-resident `hc_down_inject`, `gdn_ba`, `qsa_k/v`, `shexp_down`,
        `shexp_gate_up`; `tile_t=64` single-pass for HBM-bound `gdn_qkvz` `REG: 48`
        and `qsa_q` `REG: 48`).
      - Zero-bank-conflict grid-parallel `prefillFloatGemm` (`ffn_moe_logits`
        `4.15×`, `indexer_k_raw` `10×`), Tensor Core `IMMA.8816` `hc_gate_mix` with
        fused `cur` quantisation (`-80` launches/chunk, `REG: 54`), `dp4a.s32.s32`
        4-split `qsaFlashSplit`, 164-CTA shared-`idx_k` `qsaIdxScorePrefill`,
        token-parallel `gdn_conv_prefill` (`4.13×`) & `qsa_idx_k_store` (`20×`),
        SMEM-staged `moeGroupByExpert`, and zero-sync async MTP catch-up.
    - Validated on RTX 3090 (`test-qwen4-prefill`, `max_ctx=32768`, `kv=q8_0`,
      SM 1920 MHz, 71.3 °C, peak VRAM **`21,991 / 24,122 MiB` = `21.48 GiB < 22 GiB`**):
      - **100 % top-1** across `len=2, 5, 33, 257, 2112` (`2112 tok sparse KL = 2.353e-5`).
      - At `-Dprefill-rows=256` (`prefill_regs=187 MiB`): **`1,749.7–1,794.3 tok/s`**
        at 256 tok (**4.65–4.80×** vs `r=4`), **`1,762.6–1,786.0 tok/s`** at 1024 tok
        (**4.74–4.83×**), **`1,705.6 tok/s`** at 2048 tok (**4.65×** vs `r=4`,
        **2.34×** vs initial `728.3 tok/s` `r=64` baseline); with full `blk.40` MTP
        catch-up: **`1,515.8 / 1,535.9 / 1,481.2 tok/s`** (`256 / 1024 / 2048 tok`).
      - At `-Dprefill-rows=128` (`prefill_regs=101 MiB`): **`1,617.2 / 1,642.2 /
        1,584.4 tok/s`** (`+mtp: 1,418.5 / 1,435.7 / 1,391.6 tok/s`, `KL = 1.429e-5`).
      - At `-Dprefill-rows=64` (`prefill_regs=50 MiB`): **`1,345.9 / 1,359.3 tok/s`**
        (`+mtp: 1,225.0 / 1,222.7 tok/s`, `KL = 7.144e-6`).
      - Wired into `neutrino-serve` (`prefill_rows=256`, `prefill_half=128`,
        `prefill_quarter=64`).
  - **Two-tier VRAM LRU + pinned host RAM KV (`lot6-kv`, `#6` & `#9`, 2026-12-09)**:
    - `#6` (`zig build trace-qsa` + `tools/qsa_sim.py` on 24,576-tok × 256-step
      trace): 4-token pooled QSA has **`36.45 %` churn** (`2.74` steps persistence
      vs DSA `55 %` / `1.82`), **`61.7 %`** adjacent-layer overlap, **`1.83×`**
      `K=3` MTP union amortization, and plain per-layer LRU achieves `71–87 %`
      hit rate at `12.5–25 %` ctx (`0.12–0.26 ms/tok` PCIe 4.0 in `q8_0`).
    - `#9` (`-Dkv-host=true -Dkv-hot-blocks=2048 -Dmax-ctx=1048640`): generic
      zero-copy `CU_MEMHOSTALLOC_DEVICEMAP` `.kv_full` backing store + 164-CTA
      grid-stride `qsa_idx_score` + 64-CTA parallel bit-exact IEEE-754 radix
      top-512 `qsa_idx_select` + GPU-resident 4-way LRU VRAM hot cache
      (`qsa_kv_fill`, CUDA Graph compatible).
      **100 % bit-exact** (`0xc8e95c311558e56e` identical to in-VRAM `q8_0`,
      `16/16 top-1`, `KL mean = 6.145e-5`), **`21,105 / 24,122 MiB` (20.61 GiB)**
      VRAM + `10,880 MiB` pinned RAM at **1M context**: **`116.1 tok/s`** at 32k
      (`0.0 %` loss vs 2k `115.8`), **`105.2 tok/s`** at 256k, **`101.7 tok/s`**
      at 512k, **`95.1 tok/s`** (`10.52 ms/tok`, **2.10×** vs 1-CTA) at
      **1,048,576 tokens** (`rows=1`, single-token). With multi-row shared `idx_k`
      in `qsaIdxScoreGridStride` (`#23`, `a827067`, SM 1935 MHz, 100 % bit-exact):
      `1M r=4` dropped **`25.35 → 23.20 ms` (`-2.15 ms`)**, `512k r=3` dropped
      **`19.10 → 17.09 ms` (`-2.01 ms`)**; **1M + MTP** (`-Dmax-rows=4`, `22,183 MiB`
      VRAM + 12 GiB pinned RAM, 100 % lossless on 3,072 tokens) runs at **`299.4–309.0
      tok/s`** (`long1@256`) and **`235–247 tok/s`** across prose/code.
    - `#11` (`src/serve/prefix_cache.zig`, `src/serve/session.zig`,
      `test-qwen4-prefix-cache`): exact token-ID radix tree + host-RAM
      GDN/conv checkpoints (`~66.7 MiB`) + copy-on-write delta QSA KV/indexer
      chains (`2 GiB` LRU budget, `0` extra VRAM), wired into `neutrino-serve`
      and Web UI (`timings.cached_tokens`). **100 % bit-exact** on `2055`-tok
      sparse QSA and `4096`-tok cross-conversation switching; TTFT cut
      `6,124.6 → 100.4 ms` (**`61.0×`** live-lineage), `6,124.6 → 111.6 ms`
      (**`54.9×`** cross-conv), and `6,181.7 → 82.3 ms` (**`75.1×`** follow-up).
    - `#8` (**SealKV 4-bit QSA KV**, `-Dkv-q4-1=true`, `src/blocks/qwen4/sealkv.zig`,
      `tools/sealkv_sim.py`): offline simulation on real 2112-tok `long1` QSA
      `Q/K/V` selected **`RHT256 + asymmetric q4_1 (blk32) + 16-token F16 sink`**
      (`160 B/head` = **`3.20×`** smaller than F16, **`1.70×`** smaller than
      `q8_0`, `6.25 KiB/tok` across 10 QSA layers → **`6,400 MiB`** host RAM at
      `1M` ctx vs `10,880 MiB` = **`-4.48 GiB`**; 3-bit rejected with `MaxL2=0.42–0.48`).
      Orthogonal `RHT256` (`H_256 D`) runs once per token in warp butterflies
      (`qsa_qk_norm_rope_kv` `REG: 56`, `qsa_flash_split` 8× amortized cooperative
      unpack `REG: 64`, `qsa_flash_reduce` `invRht256` `REG: 39`; all `STACK: 0`,
      `LOCAL: 0`; `kv_sink` 320 KiB total VRAM). Verified on RTX 3090:
      `long1` (2111 tok) **`ppl = 4.9823`** (`+0.64 %` vs F16 `4.9507`),
      **`16/16 top-1`**, sparse `KL mean = 1.019e-4` (`r=1`) / `1.342e-4` (`r=3`),
      **100 % verbatim 16,476-tok NIAH passkey recall (`NEUTRINO-SEAL-74921`)**,
      100 % bit-exact prefix cache (`43 %` smaller checkpoints: `294 vs 516 MiB`),
      and **`+9.4–13.7 %` faster** than `q8_0` at `32k–512k` (`127.0 / 119.6 / 114.7
      tok/s` at `32k / 256k / 512k`, `hot=4096` in `100 MiB` VRAM, `21,308 MiB < 22 GiB`).
    - `#10` (**Coalesced 2-tier KV fill & prefetch study**, `tools/kv_prefetch_sim.py`,
      `src/blocks/qwen4/layer.zig`): offline simulation on `qsa_trace_24k.bin`
      refuted speculative cross-layer/spatial/MTP prefetching (confirming WiSP:
      `<= +0.5 %` hit rate at `top-128`, cache pollution at `top-512`) while
      exposing **`34.7–87.8 %` lock-bailout false PCIe misses** in `qsaKvFill`.
      Replaced non-blocking `cmpxchg` with a lock-free same-step pinned-hit fast
      path + bounded `nanosleep.u32 64` retry (`0` extra VRAM, **100 % bit-exact**
      `0x5aa27db34cef4c9e` on `q4_1` and `0x4cb6a77e3817c356` on `q8_0`). Paired
      alternating A-B-B-A at `1950 MHz / 61.9 °C` (`128k, hot=1024`): `r=3`
      dropped **`13.47 → 11.36 ms` (`-2.11 ms` / `+18.6 %`)** @ 2k,
      **`13.16 → 11.59 ms` (`-1.57 ms` / `+13.5 %`)** @ 32k, and
      **`13.55 → 12.07 ms` (`-1.48 ms` / `+12.3 %`)** @ 128k; paired `q4_1` vs
      `q8_0` (both with `#10`, `1950 MHz`): `q4_1` wins **`+4.2–9.4 %`** across
      `32k–128k r=1..3` (`12.07 vs 13.21 ms` @ `128k r=3`).
  - **Paged Multi-Client KV / Indexer + Multi-Slot GDN/Conv/PLE (`lot8-multiclient`, `#24`, 2026-12-10)**:
    - Opt-in `-Dmax-slots=N` (default `1`, 0 overhead for solo/Inkling builds;
      `8` for multi-client) + `abi.Step.flags` (`flag_multi_client`,
      `flag_slot_direct`) + monotonic `abi.Step.epoch` + shared `abi.Ctx.page_table`
      (`512 KiB` VRAM at `S = 8`, `page_size = 64` tokens = `16` 4-token pools).
    - Single page-table lookup translates both QSA KV (`phys_pos`) and pooled
      indexer keys (`phys_pool`); `qsa_sel_cells` stores physical positions
      directly (with bit 31 flagging per-slot SealKV `kv_sink` tokens) so
      `qsaFlashSplit` needs zero page-table lookups and `qsaKvFill` keys
      naturally on globally unique `phys_pool` (automatic cross-client sharing
      of hot system-prompt blocks).
    - Multi-slot VRAM pools for `ssm_state`, `ssm_conv`, `ple_conv`, `idx_k`
      raw ring, and `kv_sink` (`S = 8`), plus `Engine.initSharedAllPaged`,
      `writePageTableAsync`, `setStepFlagsAsync`, `statePtr`, and chunked
      prefill `flag_slot_direct` into arbitrary target slots.
    - Verified on RTX 3090 (`test-qwen4-multiclient`, `-Dmax-slots=8 -Dmax-rows=4
      -Dprefill-rows=32 -Dmax-ctx=1048576 -Dkv-q4-1=true -Dkv-host=true
      -Dkv-hot-blocks=2048`): **`21,155 MiB` (`20.66 GiB <= 22 GiB`)** total
      card VRAM + `6,400 MiB` pinned host RAM for **`1M` pooled ctx × `8`
      active slots**; **16/16 (100 % bit-exact)** concurrent 4-client batched
      decode logits (`phases_graph`) across staggered positions (`24`, `84`,
      `100`, `2055` sparse) with scrambled/reversed physical pages up to page
      `16,200` and **`321.0 µs` CoW Free Fork** (`copySlotStateAsync`, 0-copy KV).
  - **Multi-Row `B = 1..8` Batched Decode Optimization (`lot8-multiclient`, `#25`, 2026-12-10)**:
    - Extended all multi-row kernels (`prim.gemv`, `prim.gemvSet`, `prim.floatGemvShared`,
      `hc_down`, `hc_gate_mix`, `splitK2Q8Gemv`, `gdnDeltaUpdateSq`, `ffn_moe_router`,
      `ffn_moe_shexp_gate_up`, `ffn_moe_shexp_down`) to `-Dmax-rows=8` (`B = 1..8`
      pre-captured CUDA graphs `phases_graph`) while leaving `max_rows <= 4` solo MTP
      untouched (**0 % regression**: `test-qwen4-mtp` `170.5 tok/s` `r=1`, `258.3 tok/s`
      `dyn m>=1.5`, `draft 282.6 µs`, SM 1950 MHz).
    - 2-warp sorted MoE deduplication up to `64` unique experts in `ffn_moe_router`
      with compact 32-bit `moe_uniq_meta` (`8`-bit `row_mask` + `8 × 3`-bit `pick`);
      direct `.run` `ffn_moe_shexp_gate_up` reducing only active `row_mask` bits
      (`STACK: 64 → 0`, `5.55 → 4.10 ms` at `B = 8`); L2-direct SMEM-free
      `ffn_moe_shexp_down` (`SHARED: 800 B, STACK: 0`); `8`-warp `prim.gemv` /
      `prim.gemvSet` (`+50 %` SM occupancy, `gdn_proj + qsa_qkv` `2.77 → 2.47 ms`,
      `output.weight` `1.45 → 1.22 ms`); CoW-deduplicated physical-pool `idx_k` scan
      in `qsaIdxScoreGridStride` (`STACK: 32 → 0`); software-pipelined multi-slot
      `gdnDeltaUpdateSq`.
    - Verified on RTX 3090 (`test-qwen4-multiclient`, `-Dmax-rows=8 -Dmax-slots=8
      -Dact-bits=8 -Dkv-q4-1=true`, SM `1950 MHz`, `55–59 °C`, **32/32 100 % bit-exact**):
      - **`32k` in-VRAM (`21,009 MiB` = `20.52 GiB <= 22 GiB`, `0` host RAM)**:
        `B=1` **`144.6 tok/s`** (`6.92 ms`), `B=2` **`204.9 tok/s`** (`9.76 ms`),
        `B=4` **`316.0 tok/s`** (`12.66 ms`, `79.0/client`),
        **`B=8` `429.0 tok/s` (`18.65 ms`, `53.6/client`)**.
      - **`1M` pooled ctx (`kv_host=true, hot=2048`, `21,231 MiB` = `20.73 GiB <= 22 GiB`
        VRAM + `6,400 MiB` host RAM)**: `B=1` `7.60 → 6.93 ms` (**`144.3 tok/s`**),
        `B=2` `11.19 → 10.16 ms` (**`196.9 tok/s`**), `B=4` `14.58 → 13.11 ms`
        (**`305.1 tok/s`**, `76.3/client`), **`B=8` `21.43 → 19.26 ms` (`415.4 tok/s`,
        `51.9/client`, `+11.3 %`)**.
  - **Iteration-Level Continuous Batching Scheduler (`lot8-multiclient`, `#26`, 2026-12-10)**:
    - `PagePool` (`O(1)` ref-counted physical `64`-token page allocator with
      recycled-page `kv_hot_meta` flush tracking) and `RadixPageCache` (exact
      token-ID radix tree sharing immutable `64`-token physical KV & `idx_k`
      pages with **0 bytes of KV duplicated** + LRU leaf eviction + host-RAM
      `RecurrentSnapshot` checkpoints `~62.5 MiB` at page boundaries) in
      `src/serve/page_cache.zig`.
    - `ContinuousScheduler` (`src/serve/scheduler.zig`): manages `S = 8` active
      VRAM slots, `16,384` physical pages (`1M` pooled ctx), interleaved
      chunked prefill (`prefill_gpu`, `1` chunk/step so active streaming clients
      never stall), `B = 1..8` batched decode with per-client `Sampler`
      (`temperature`, `top_p`, `top_k`, `seed`), `StreamDecoder`, `<think>`
      split, `StopMatcher`, `DeltaSink`, host-RAM slot preemption (`swapOut` /
      resume for `> max_slots` concurrent requests), automatic CoW on shared
      tail pages (`copyPhysicalPageAsync`), and **dynamic solo MTP switching**
      (engages native `blk.40` speculative decoding when `B == 1` with no
      competing requests, and cleanly commits `ssm_state` back to the client's
      slot the moment a 2nd request arrives).
    - Verified on RTX 3090 (`test-qwen4-scheduler`, `-Dmax-rows=8 -Dmax-slots=8
      -Dprefill-rows=32 -Dact-bits=8 -Dmax-ctx=1048576 -Dkv-q4-1=true
      -Dkv-host=true -Dkv-hot-blocks=2048`): peak VRAM **`21,941 MiB`
      (`21.43 GiB <= 22 GiB`)** with `1M` pooled ctx + `8` slots + prefill +
      native MTP all loaded; **12 simultaneous requests** (`81` steps in
      `3685.7 ms`, `peak_decode_B = 8`, solo MTP `5/6` accepted): **10/10
      greedy 100 % bit-exact** (including mid-flight `swapOut` preemption,
      `192`-tok CoW prefix hits across 6 concurrent clients, and `2060`-tok
      sparse QSA interleaved prefill), **2/2 sampled 100 % deterministic**, and
      **0 slot/page leaks** (`16,384/16,384` pages returned).
  - **Concurrent Multi-Stream HTTP/SSE Server + Live UI Telemetry (`lot8-multiclient`, `#27`, 2026-12-10)**:
    - Upgraded `src/serve/http.zig` (`serveMultiClient`, `MultiClientHub`,
      ref-counted per-request `Channel` with non-blocking TCP I/O and immediate
      disconnect cancellation) and `src/serve/main.zig` (automatically selects
      `ContinuousScheduler` + `serveMultiClient` when built with `-Dmax-slots > 1`,
      keeping solo `-Dmax-slots=1` intact).
    - Extended `GET /health` with live multi-client telemetry (`active_slots`,
      `max_slots`, `queued_requests`, `kv_used_tokens`, `kv_total_tokens`,
      `shared_prefix_pages`, `aggregate_decode_tps`) and added live header pills
      (`slots B/8`, pooled `KV`, live `tok/s`) to `src/serve/ui.html`.
    - Live-benchmarked end-to-end over HTTP/SSE (`tools/bench_multiclient.py`,
      `max_tokens = 128`, `1M` ctx × `8` slots × `B = 8` + MTP solo, SM `1935 MHz`,
      `56.9 °C`, peak VRAM **`21,941 MiB = 21.43 GiB <= 22 GiB`**):
      - `B = 1` (dynamic solo MTP): `157.5 tok/s` decode (`139.2` client wall)
      - `B = 2`: `222.7 tok/s` decode (`181.1` wall, `2/8` slots)
      - `B = 4`: `321.0 tok/s` decode (`253.3` wall, `4/8` slots)
      - **`B = 8`**: **`413.2 tok/s` aggregate decode** (`321.5` wall incl. prefill,
        `8/8` slots, `58.9 tok/s` per client)
      - Abrupt TCP disconnect cleanup: `active_slots = 0` in **`123.8 ms`**, zero
        dropped tokens, zero leaks.
  - **Free Agent Fork & 100 % Exact Branch Merge API (`lot8-multiclient`, `#28`, 2026-12-10)**:
    - Persistent branchable sessions in `src/serve/scheduler.zig` (`createSession`,
      `forkSession`, `mergeSessions`, `submitOnSession`, `deleteSession`,
      `listSessions`) and HTTP endpoints in `src/serve/http.zig` (`GET /v1/sessions`,
      `POST /v1/sessions`, `POST /v1/sessions/{id}/fork`, `POST /v1/sessions/merge`,
      `DELETE /v1/sessions/{id}`, plus optional `session_id` on
      `/v1/chat/completions` and `/v1/completions`).
    - **Free Agent Fork**: retains all parent physical KV & `idx_k` pages
      (**0 bytes KV duplicated, 0 ms copy**) and clones the `~62.5 MiB` GDN/conv/PLE/sink
      state via async VRAM-to-VRAM `cuMemcpyDtoDAsync` (or host-RAM snapshot when
      `> max_slots` children are forked), with automatic CoW on shared partial tail pages.
    - **100 % Exact Branch Merge** (Longest-Branch CoW + Fast Delta Replay): forks
      the longest branch at zero KV cost and replays only divergent delta tokens via
      batched chunked prefill.
    - Verified on RTX 3090 (`test-qwen4-scheduler` Phase 4, `1M` ctx × `8` slots ×
      `B = 8` + MTP): **4 concurrent forks at `2055`-tok sparse context** in
      **`<= 337.9 µs`** (`< 0.34 ms`, **0 KV pages copied**), parallel divergent
      execution with CoW on partial page 32, merge reusing `2070` tokens + replaying
      `20` delta tokens in **`70.7 ms`**, **10/10 100 % bit-exact** against a cold
      sequential prompt, and **0 page leaks** after `deleteSession`.
  - **Dynamic Elastic MoE VRAM (`lot9-elastic`, `#22`, 2026-12-10)**:
    - Opt-in `-Delastic-vram=true` (0 % impact on default/Inkling builds) moves
      the `120` routed MoE expert tensors (`16,640 MiB` = `16.25 GiB`, 86.6 % of
      weights) out of `gpu.weights` (`19.22 → 2.58 GiB`), leaving only `u64[256]`
      device pointer tables (`240 KiB` total) read via `expertRow` in
      `src/blocks/qwen4/{layer,prefill}.zig`, plus a `10 KiB` `moe_log` buffer.
    - `ElasticExpertPool` (`src/serve/elastic_moe.zig`): full `16.25 GiB` pinned
      zero-copy host mirror (`cuMemHostAlloc(DEVICEMAP)`, `12.7 GB/s = 98.7 %`
      DMA), `160 × 104 MiB` elastic VRAM slabs (`cuMemAlloc`/`cuMemFree`),
      double-stream async `copy_stream` with 1-step quarantine (zero data-races,
      CUDA Graphs 100 % intact), adaptive `auto` multi-policy cache (`W-TinyLFU` /
      `Decay-LFU` / `LRU` / `pinned`), and `GET/POST /v1/vram/budget` in
      `src/serve/http.zig`.
    - Verified on RTX 3090 (`test-qwen4-elastic`, `-Delastic-vram=true -Dmax-slots=8
      -Dmax-rows=4 -Dprefill-rows=32 -Dmax-ctx=1M -Dkv-q4-1=true -Dkv-host=true`):
      - **100 % VRAM (`160/160` slabs)**: `21,257 MiB <= 22 GiB`, **`171.0 tok/s`**
        (0 % regression vs non-elastic!).
      - **Hot shrink `-4 GiB` (`120/160` slabs)**: **`51.0 ms`**, `17,097 MiB`
        (`-4,160 MiB` real VRAM returned to driver), **32/32 100 % bit-exact**.
      - **Hot shrink `-8 GiB` (`80/160` slabs)**: **`53.3 ms`**, `12,937 MiB`
        (`-8,320 MiB` real VRAM returned to driver), **32/32 100 % bit-exact**.
      - **Hot grow back to `100 %` (`160/160` slabs)**: **`690.7 ms`**,
        **`171.0 tok/s`**, **32/32 100 % bit-exact**.
  - **Proactive VRAM Auto-Guard, CLI Wrapper & Live UI Slider (`lot9-elastic`, `#29`, 2026-12-10)**:
    - Added `--auto-vram` (200 ms watchdog signaling the GPU thread to shrink
      elastic MoE slabs above `21.5 GiB` in `~26 ms` and progressively re-grow
      below `18.5 GiB` after 5 s cooldown), `--vram-budget`, and `--vram-policy`
      to `neutrino-serve` (`src/serve/{http,main}.zig`), plus per-layer
      `LayerConfig.elastic_vram` so native MTP (`blk.40`) coexists seamlessly
      with `-Delastic-vram=true`.
    - Added live elastic telemetry (`elastic_enabled`, `auto_vram`, `moe_vram_mib`,
      `moe_resident_pct`, `moe_hit_rate`, `moe_policy`) to `GET /health` and an
      interactive **Elastic MoE VRAM slider + presets (`25%/50%/75%/100%`) + policy
      selector** to `src/serve/ui.html`.
    - Added deterministic CLI wrapper `tools/neutrino-vram` (`tools/neutrino-vram
      8G <cmd...>`). Live-verified on RTX 3090: `neutrino-vram 8G` freed `8 GiB`
      in **`77.6 ms`**, allowing a real `6 GiB` CUDA sidecar allocation with zero
      OOM (`card_used = 20,072 MiB`), and restored slabs in **`33.9 ms`** on exit;
      `--auto-vram` automatically shrank `87.5% -> 74.4%` (`-2,184 MiB`) in
      **`26.6 ms`** on an external `2.5 GiB` CUDA allocation.
  - **Zero-Cost Generic Architecture Refactor (`lot10-generic`, `#30`–`#32`, 2026-12-10)**:
    - `#30` (`src/serve/spec.zig`, `src/runtime/layout.zig`, `src/serve/{page_cache,elastic_moe,scheduler,http}.zig`):
      Introduced comptime `ServeSpec` (`spec.qwen4`), auto-derived `Layout.per_slot_states` /
      `kv_full_buffers` / `kv_hot_meta_buffers`, generic `RecurrentSnapshot`,
      `elastic_moe.Pool(Spec)`, and `scheduler.Scheduler(Spec)` — eliminating all hardcoded
      Qwen4 layer/state loops (pure Transformers compile with 0-byte recurrent overhead).
      Verified **0 % PTX change** (`tools/ptx_same.py`) and **100 % bit-exact** GPU
      `test-qwen4-scheduler` (Phases 1–4, 1M ctx × 8 slots, Free Fork & Exact Merge).
    - `#31` (`src/blocks/ops/{rope,attn,moe,gdn,root}.zig`): Extracted reusable comptime GPU
      building blocks (`PagedKv`, `OnlineSoftmax`, `expertRow`/`logMoePick`/`selectTopKSoftmax`,
      RoPE/NeoX, GDN activations & delta update) and wired `qwen4/{layer,prefill}.zig` onto them
      with **0 % PTX change** (`tools/ptx_same.py`).
    - `#32` (`src/tokenizer/root.zig`): Added multi-format `ChatFormat` (`chatml`, `llama3`,
      `gemma`, `mistral`) with automatic GGUF `tokenizer.chat_template` / `general.architecture`
      detection and anti-injection (`allow_special = false` on message bodies). Verified unit
      tests across all 4 formats + 100 % bit-exact `test-qwen4-tokenizer` (`p1` + `long1` 2112 tok).
  - **Tensor-Core `IMMA.16816` & Coalesced `Q5_K` Prefill Acceleration (`lot11-prefill`, `#33`, 2026-12-10)**:
    - Upgraded `src/blocks/qwen4/prefill.zig` with `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`
      (`imma16816`) + 100 %-coalesced `LDG.E.128` SMEM weight streaming & hoisted `header`/`qh`
      for wide `Q5_K` projections (`gdn_qkvz`: `3.34 → 1.75 µs/tok`, **+91 %**), SMEM-staged
      `k/q/decay/beta` across 8 rows/head in `gdnDeltaUpdateSqPrefill`, and 1-pass register
      preloading for `ple_key` BF16 in `prefillFloatGemm`.
    - Verified on RTX 3090 (`test-qwen4-prefill`, `max_ctx=4096`, `act_bits=8`, all `top-1` exact):
      - `prefill-rows=64`: `1,550.1` → **`1,600.6 tok/s`** (`256 tok`), `1,595.9 tok/s` (`1024 tok`, `KL = 1.179e-5`).
      - `prefill-rows=128`: `1,842.4` → **`1,954.5 tok/s`** (`523.9 ms` / 1024 tok, **`5.20×`** vs baseline, `KL = 1.545e-5`).
      - `prefill-rows=256`: **`2,148.1 tok/s`** (`476.7 ms` / 1024 tok, **`983.2 ms` / 2048 tok**, **`5.72×`** vs baseline, `21,229 MiB` VRAM, `KL = 1.427e-4`).
  - **`IMMA.16832` + L2 CTA Swizzle + Gate/Up Warp Split + 2-Phase BF16 WY GDN (`lot11-prefill`, `#34`, 2026-12-10)**:
    - Upgraded all quantised prefill GEMMs (`prefillGemm`, `prefillSplitKQ8Gemm`, `hc_gate_mix`,
      `shexpPrefillGateUp`, `moePrefillGateUp`, `moePrefillDown`) to `Q8_32` (`quantizeSub32`) +
      **`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`** (`imma16832`, 4× TC throughput, 2× fewer
      FP32 scale/min FMAs, early-skip `tile_len > nt * 8`), **L2-persistent CTA swizzle** on dense
      GEMMs, float GEMMs, `hc_gate_mix`, `shexp_gate_up`, and `qsa_flash_split`, **Gate/Up Warp Split**
      (`per_cta = 4`, warps `0..1` gate / `2..3` up, zeroing `moe_gate_up` `REG:161 STACK:24 → REG:82–116 STACK:0`)
      with `tile_t = 32` at `r=256`, coalesced `LDG.E.128` `BF16`/`TF32` TC `prefillFloatGemm`
      (`ffn_moe_logits`: `5.93 → 3.56 ms`), and **2-phase Chunk-Parallel WY Gated DeltaNet (`C = 32`)
      on `BF16` Tensor Cores** (`gdn_wy_prep` `28.5 µs` + `gdn_delta_prefill` `138.1 µs`, `22.5 KiB`
      SMEM = 2 CTAs/SM, FP32 persistent state, `+1 MiB` scratch: **`10.1 → 5.00 ms`**, **2.02×**).
    - Verified on RTX 3090 (`test-qwen4-prefill`, `max_ctx=4096`, `act_bits=8`, SM ~1920 MHz, 56 °C, all `top-1` 100 % exact, `STACK: 0` across all hot kernels):
      - `prefill-rows=64`: **`1,615.7 tok/s`** (`633.8 ms` / 1024 tok, **`4.29×`**, `KL = 1.178e-5`, `21,093 MiB`).
      - `prefill-rows=128`: **`2,373.2 tok/s`** (`431.5 ms` / 1024 tok, **`6.32×`**, **+21.4 %** vs `#33`, `KL = 8.511e-6`, `21,139 MiB`).
      - `prefill-rows=256`: **`3,057.4 tok/s`** (`334.9 ms` / 1024 tok, **`84.0 ms` / 256 tok**, **`695.7 ms` / 2048 tok**, **`8.14×`** vs baseline, **+42.3 %** vs `#33`, `KL = 3.577e-4`, `21,229 MiB` VRAM).
  - **Generic Comptime Register Aliasing & `r=512 / r=1024` Prefill (`lot11-prefill`, `#35`, 2026-12-10)**:
    - Added generic `alias_group: u8 = 0` to `model.desc.Register`, `model.budget.vram`, and
      `runtime.Layout` (group `0` persistent; distinct non-zero groups overlay the same arena
      offset with 0 % overhead on default/Inkling/decode builds).
    - Overlaid the 5 disjoint scratch groups (`1=PLE`, `2=GDN`, `3=QSA`, `4=MoE`, `5=HC_MIX`) in
      `src/blocks/qwen4/prefill.zig`, cut `qsa_prefill_splits` to `2` for `r >= 512`, and doubled
      `tile_t` (`64` on `prefillSplitKQ8Gemm`, `32` on `hc_gate_mix`) for `r >= 512` (`STACK: 0`):
      - `prefill-rows=256`: `prefill_regs` **`181 → 70 MiB`** (**`-61 %`**), **`3,079.4 tok/s`** (`332.5 ms` / 1024 tok, `8.20×`, `KL = 3.577e-4`, `21,119 MiB`).
      - `prefill-rows=512`: `prefill_regs = 141 MiB` (**40 MiB less than old `r=256`**), **`3,418.7 tok/s`** (`299.5 ms` / 1024 tok, **`9.11×`**, `3,278.3 tok/s` / 2048 tok, `KL = 2.264e-5`, `21,189 MiB`).
      - `prefill-rows=1024`: `prefill_regs = 283 MiB`, **`3,698.4 tok/s`** (`276.9 ms` / 1024 tok, **`9.85×`**, **`3,538.4 tok/s` / 2048 tok**, `3,086.5 tok/s` / 256 tok, `KL = 1.030e-4`, **`21,331 MiB <= 22 GiB`**).
  - **Tile-Balanced MoE Work Queue & `HMMA.16816.F16` QSA FlashAttention-2 (`lot11-prefill`, `#36`, 2026-12-10)**:
    - **Tile-balanced `(expert, k_base)` work queue** in `moeGroupByExpert` + `moePrefillGateUp` (`REG: 108, STACK: 0`) & `moePrefillDown` (`REG: 127, STACK: 0`): replaces per-expert sequential `while (k_base < count)` loops with a flat `(expert << 16) | k_base` work-tile queue (`0` extra VRAM), eliminating hot-expert straggler wave tails across all 40 layers and enabling concurrent L2 weight sharing across hot-expert tiles (`3,698.4 → 3,867.7 tok/s` at `r=1024`, 100 % bit-exact).
    - **Tensor-Core `HMMA.16816.F16` FlashAttention-2** (`qsaFlashDenseTc`, `REG: 125, STACK: 0, SHARED: 20 KiB` = 2 CTAs/SM) with L2-swizzled GQA heads and fused `qsa_gate` + `quantizeSub32` epilogue directly into `qsa_op` (bypassing `qsa_flash_out`) for dense causal chunks (`pos < 2048`, F16 KV, `act_bits=8`), while sparse (`pos >= 2048`), short (`live < 16`), and `kv_q8`/`kv_q4` fall through cleanly to `qsaFlashSplit` + `qsaFlashReduce` (`3,867.7 → 4,030.4 tok/s` at `r=1024`, `-41 ms` on 2048 tok, **2× better KL**).
    - Verified on RTX 3090 (`test-qwen4-prefill`, `max_ctx=4096`, `act_bits=8`, all `top-1` 100 % exact):
      - `prefill-rows=256`: **`3,285.9 tok/s`** (`311.6 ms` / 1024 tok, `8.72×`, `3,210.1 tok/s` / 2048 tok, `3,171.1 tok/s` / 256 tok, `KL = 2.221e-4`, `21,119 MiB`).
      - `prefill-rows=512`: **`3,685.8 tok/s`** (`277.8 ms` / 1024 tok, `9.80×`, `3,642.0 tok/s` / 2048 tok, `3,184.9 tok/s` / 256 tok, `KL = 9.147e-6`, `21,189 MiB`).
      - `prefill-rows=1024`: **`4,030.4 tok/s`** (`254.1 ms` / 1024 tok, **`10.68×`** vs baseline, **`3,970.4 tok/s` / 2048 tok** (`515.8 ms`, `10.64×`), `3,204.6 tok/s` / 256 tok, `+mtp catchup: 2,995.0 / 2,957.1 tok/s`, `KL = 4.961e-5`, **`21,331 MiB <= 22 GiB`**).
  - **SMEM Atomic MoE Grouping, 4-Warp HC/Q8 Split-K & Compact `24 KiB` `Q5_K` `tile_t=64` (`lot11-prefill`, `#37`, 2026-12-10)**:
    - Driven by `nsys --cuda-graph-trace=node` (`247.5 ms` GPU busy, `0.01 ms` CUDA-graph gaps):
      - **`moeGroupByExpert`**: replaced `O(256 × 8192)` per-expert full scans (`9.4 ms`) with 256-thread SMEM atomic histogram + scatter (`O(live * top_k / 256)`, `2 KiB` SMEM).
      - **`idx_raw_ring` & `qsaIdxKRawSave`**: aligned `idx_raw_ring` to `cfg.stateRows()` in `root.zig`/`prefill.zig` (fixing `idx_k` layout offset for `r >= 128` and cutting 2112-tok sparse KL by **4.6–11.6×**) and clamped `keep = @min(live, kpool)` (`1.8 ms → ~0.01 ms`).
      - **`moeCombinePrefill`**: vectorized to `@Vector(4, f32)` (`LDG.E.128` / `STG.E.128`, 4× smaller grid).
      - **4-warp `prefillSplitKQ8Gemm` & `hc_gate_mix`**: upgraded `linear_attn_out`, `attn_output`, `hc_down_inject` (`REG: 80, STACK: 0, 24 KiB` via 64-byte coalesced weight staging + `tile_t=64`, runtime `while (sub32 < 8)` keeping `hc_down` at 2 CTAs/SM), and `hc_gate_mix` (`4` warps/CTA = 64 cols, coalesced `STG.E.128` `cur` store, parallel 2× `quantizeSub32`, `REG: 95, STACK: 0, 12 KiB`).
      - **Compact `Q8_32` staging (`stageImmaSuperblock32`) & `tile_t=64` `Q5_K`/`Q8_0` `prefillGemm`**: halves `smem_s`/`smem_n` from 16 to 8 entries (`20 KiB`) + `4 KiB` half-superblock `Q5_K` `qs` SMEM = **`24 KiB` exact (2 CTAs/SM)** with `REG: 110, STACK: 0` on `gdn_qkvz` and `REG: 72, STACK: 0` on `qsa_q`.
    - Verified on RTX 3090 (`test-qwen4-prefill`, `max_ctx=4096`, `act_bits=8`, **5/5 100 % exact top-1**):
      - `prefill-rows=256` (`70 MiB`, `20,985 MiB` card): **`3,482.2 tok/s`** (`294.1 ms` / 1024 tok), `3,426.7 tok/s` / 2048 tok, `3,365.6 tok/s` / 256 tok, `KL = 1.916e-5`.
      - `prefill-rows=512` (`141 MiB`, `21,055 MiB` card): **`4,068.1 tok/s`** (`251.7 ms` / 1024 tok — **>4k tok/s at `r=512`**), `4,022.5 tok/s` / 2048 tok, `KL = 1.073e-5`.
      - `prefill-rows=1024` (`283 MiB`, **`21,197 MiB` = `20.70 GiB <= 22 GiB`**): **`4,527.6 tok/s`** (`226.2 ms` / 1024 tok, **`24.98×`** vs `r=1`, **`+497.2 tok/s`** vs `#36`), **`4,476.2 tok/s`** (`457.5 ms` / 2048 tok, `24.87×`), `3,370.3 tok/s` / 256 tok, **`KL = 1.073e-5`**.
  - **Paired `Q5_K` Nibbles, `shexp_gate_up` `tile_t=64` & Float GEMM `tile_t=32` (`lot11-prefill`, `#38`, 2026-12-10)**:
    - Paired `is_hi = 0..1` per `loc_pair` in `prefillGemm` `Q5_K` (single SMEM load per pair, zero runtime `is_hi` branch, `REG: 118, STACK: 0`), bumped `shexpPrefillGateUp` to `tile_t=64` (`20 KiB` SMEM, runtime `while (sub32 < 8)`), and bumped `prefillFloatGemm` (`ffn_moe_logits`, `qsa_idx_q`) to `tile_t=32` (`16–24 KiB` SMEM, `REG: 56–62, STACK: 0`).
    - Verified on RTX 3090 (`test-qwen4-prefill`, `max_ctx=4096`, `act_bits=8`, **5/5 100 % exact top-1**):
      - `prefill-rows=1024` (`283 MiB`, **`21,197 MiB` = `20.70 GiB <= 22 GiB`**): **`4,577.3 tok/s`** (`223.7 ms` / 1024 tok, **`25.25×`** vs `r=1`, ~`4,750 tok/s` pure GPU), **`4,529.6 tok/s`** (`452.1 ms` / 2048 tok, `25.19×`), `KL = 1.073e-5`.
      - `prefill-rows=512` (`141 MiB`, `21,055 MiB`): **`4,069.6 tok/s`** (`251.6 ms` / 1024 tok), `4,024.2 tok/s` / 2048 tok, `KL = 1.073e-5`.
      - `prefill-rows=256` (`70 MiB`, `20,985 MiB`): **`3,438.0 tok/s`** (`297.8 ms` / 1024 tok), `3,387.7 tok/s` / 2048 tok, `KL = 1.916e-5`.
  - **`HMMA` QSA for `kv_q4_1`/`kv_q8_0` & Batched `qwen4_mtp_prefill` (`lot11-prefill`, `#39`, 2026-12-10)**:
    - Extended `qsaFlashDenseTc` (`HMMA.16816.F16`) to `kv_q8_0` (on-the-fly `i8*scale` dequant into `f16x2` SMEM) and `kv_q4_1` (`SealKV` `loadKvF16OrSeal4` + sink tokens + warp `sealkv.invRht256Warp` fused into the epilogue before `qsa_gate` + `quantizeSub32`).
    - Added generic `Layout.fillSharedDual` / `Engine.initSharedDual` + 1-layer companion `qwen4_mtp_prefill` (`r <= 256`, `~78 MiB` aliased scratch, 0 duplicated weights/KV) with `.q5_k` IMMA.16832 support across `prefillSplitKQ8Gemm`, `shexpPrefillGateUp`, `moePrefillGateUp`, and `moePrefillDown` (`stageIndirectImmaSuperblock32`, 0 extra SMEM), wired into `Qwen4Session` (`neutrino-serve`) and `test-qwen4-prefill`.
    - Verified on RTX 3090 (`test-qwen4-prefill`, `r=1024`, `max_ctx=4096`, `act_bits=8`, **5/5 100 % exact top-1**):
      - `kv_q4_1` (`21,364 MiB`): **`4,020.9 tok/s`** (`254.7 ms` / 1024 tok), **`+mtp catchup: 3,727.2 tok/s`** (`274.7 ms`, MTP catch-up **`185.7 → 20.0 ms`**, **9.3× faster**); `2048 tok`: **`3,976.4 tok/s`** (`+mtp: 3,688.1 tok/s`, MTP **`389.9 → 40.3 ms`**, **9.7× faster**); `KL = 1.190e-5`.
      - `kv_q8_0` (`21,384 MiB`): **`4,170.5 tok/s`** (`245.5 ms` / 1024 tok), **`+mtp catchup: 3,820.1 tok/s`** (`268.1 ms`); `2048 tok`: **`4,086.2 tok/s`** (`+mtp: 3,751.6 tok/s`, `KL = 4.630e-6`).
  - **`lot8-multiclient` (`#24`–`#28`), `lot9-elastic` (`#22`, `#29`), `lot10-generic` (`#30`–`#32`), & `lot11-prefill` (`#33`–`#39`) complete.**
    Ticket `#12` (mid-context edit repair) measured and closed (GDN drift 12–30 % at W=512; exact CoW radix cache remains optimal for Qwen4).
  - **OpenAI Tool Calling (`#42`) & Live Metrics Dashboard (`#43`, 2026-12-10)**:
    - `src/serve/tool_call.zig` + `src/tokenizer/root.zig` + `src/serve/http.zig`: native Qwen4 `# Tools` prompt injection (`<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` with JSON fallback), streaming SSE (`delta.tool_calls`) & non-streaming `tool_calls` parsing with `finish_reason: "tool_calls"`, assistant `tool_calls` history replay, `role: "tool"`, and OpenAI array/text `content` parts — validated live end-to-end (non-stream + stream SSE + multi-turn tool loop) for coding agents (`pi code`).
    - `src/serve/metrics.zig` + `src/serve/metrics.html`: thread-safe 200-request ring buffer (`GET /v1/metrics` JSON API for scripts/agents + `GET /metrics` live dark dashboard with KPI cards, 4 SVG sparklines, and recent requests table, linked from `src/serve/ui.html`).
  - **Serve Hardening, Fast Builds & `full-1m` Prefill Acceleration (`lot12-serve`, `#45`, `#46`, `#58`, `#62`, `#63`, `#65`, `#66`, 2026-12-11)**:
    - Reusable ZON build profiles (`profiles/full-1m.zon`, `solo-32k.zon`, `solo-1m.zon`, `low-vram-elastic.zon`, `-Dprofile=<name>`, `zig build profiles`), `-Dfast-host=true` (`42 → 12.8 s` host rebuild while GPU kernels stay `.ReleaseFast`), single-backend comptime gating (`http.Backend` & `qwen4_mtp_prefill`), and `--ui-dir <dir>` live HTML reload (`#63`).
    - Fixed solo-MTP drafter alignment (`#58`: `pass_tokens[i + 1]`, `res_hc[d0_rows - 1]`, prompt-lookup catch-up), stop-mid-draft rewind & EOS draft stop (`#46`), and error lineage invalidation (`#45`), validated bit-exact on RTX 3090 (`test-qwen4-scheduler`).
    - Hardened `<tool_call>` parsing (`#62`, `#66`): rejected truncated calls (`</function>`/`</parameter>` required, `finish()` emits unclosed calls as text, `finish_reason: "length"` preserved), stopped dropping unparsable `<tool_call>...</tool_call>` blocks, enforced JSON-object `arguments` + schema-aware XML typing, and emitted native Qwen4 `<tool_call>` (`248058`) / `</tool_call>` (`248059`) control tokens with anti-injection (`test-qwen4-tokenizer`).
    - Accelerated `full-1m` (`kv_host=true, kv_q4_1=true, elastic_vram=true, r=1024, 1M ctx`) prefill (`#65`): generic `Register.max_rows_cap`, `64`-row tiled `qsa_idx_scores` (`prefill_regs 1,227 → 308 MiB`, **`-919 MiB` VRAM freed** — **100 % MoE = `16,640 MiB`** now fits at **`22,077 MiB = 21.56 GiB <= 22 GiB`**!), and lock-free deduplicated per-layer VRAM KV staging (`qsa_kv_stage`, `40 MiB` = `16,384` unique pools = `65,536` tokens) for sparse `qsaFlashSplit`. Verified on RTX 3090: **5/5 top-1 exact**, `2112 tok sparse KL = 2.723e-5`, **`3,702.3 tok/s`** (`1024` tok), **`2,630.0 tok/s`** (`10k` cold), **`2,714.1 tok/s`** (`32k` sparse, **~5.6×** vs ~480 tok/s baseline).

- **Inkling 2 Mini (`-Dtarget-model=inkling2_mini`)**: steps 1 to 6 closed
  (98 tok/s, 1.65x llama.cpp); step 7 has multi-row passes and stand-in draft
  transactions (`docs/design/step7.md`). All Inkling unit tests and targets
  remain built and tested.

## Speed

Decode of long1, 1100 tokens, logits read back at every token, card at rest
(61 to 67 °C, SM clock 1896 to 1942 MHz, 2026-11-25): **10.15 to 10.21 ms
per token, about 98 tok/s**. That is the mean over a context that grows from
0 to 1100 tokens; over the last 32 tokens, the window full, it is 10.28 ms
(97 tok/s). The harness prints both.

Against llama.cpp, runs in turn on the same tokens, card at rest
(2026-11-25): 2048 tokens, 96.2 to 96.6 tok/s against 58.4, a ratio of
1.65; 256 tokens, 99.2 to 100.1 against 59.1 to 59.2, a ratio of 1.68.

Where a token goes (`tools/budget.py` on a trace of the last 32 tokens, at
rest; bytes are those of the device layout):

| post | launches | ms | MB read | floor ms | of the bandwidth | above the floor |
|---|---|---|---|---|---|---|
| experts (two products) | 96 | 2.73 | 1874 | 2.00 | 73 % | 0.73 |
| projections of attention | 96 | 2.05 | 1385 | 1.48 | 72 % | 0.57 |
| scores and values | 96 | 0.62 | 204 (estimate) | 0.22 | 35 % | 0.40 |
| head | 1 | 0.66 | 576 | 0.62 | 94 % | 0.04 |
| levels (everything small) | 511 | 4.05 | 303 | 0.32 | 8 % | 3.72 |
| token | 800 | 10.10 | 4342 | 4.64 | 46 % | 5.46 |

The floor is bytes read divided by 936 GB/s: 216 tok/s. The engine is at
46 % of it.

The host is not in the way: queuing a step takes 6 µs of a token, and
about 70 µs go to the harness's own fingerprint of the logits. Under
`nsys` the same call takes 0.6 ms (the tracer's cost on a graph of 800
nodes): a trace's wall time per token is not the engine's. And two traces
compare only if taken one after the other: kernels nobody touched differ
by 1 % from one day's trace to the next.

Several rows per step (`-Dmax-rows=4`, sections 36, 37 and 40): a pass
gives, row by row, the bits of single steps. The attention projections and
the head read their weights once for all the rows of a pass; the experts
still read theirs once per row. A pass cost about 1.40 single tokens for
2 rows, 1.77 for 3, 2.20 for 4 (a desktop at work on the card) before two
changes worth 0.64 ms on a pass of four (sections 42 and 43); to be taken
again at rest.

The transaction of speculative decoding runs with stand-in drafts
(section 38): rows kept up to the first wrong draft, the next pass writing
over the rest, every kept row the bits of its single step whatever the
share of right drafts. With two rows a pass it gives 1.37 times the single
steps when every draft is right, 1.14 at 68 %, 1.01 at 50 %, 0.67 at none
(a desktop at work on the card; the drafter's own time not counted).

The model's own drafter, run by llama.cpp on this card (section 39,
`tools/spec_accept.py`): its first draft is accepted 57 % of the time on
prose, 87 % on code, and the ones behind far less (27 % and 70 % for the
second). At this engine's price of a pass that is 1.09 times the single
steps on prose and 1.36 on code, before the drafter's own time, which is
not known here.

## Correctness

`tools/check.py` runs the checks below except the perplexity (a recorded
experiment, `-Dref-model-nll=true`) and compares what the harness prints
with `tests/fingerprints.json`.

- Unit tests of every kernel family; lint.
- The grid barrier's stress test (`zig build test-barrier`, under a
  second): 1.3 billion words exchanged between CTAs across 754 thousand
  barriers, on the grids the engine uses and around them, with CTAs that
  arrive late and an arrival count that wraps; none wrong, also with the
  whole model decoding in another process. The same kernel without the
  fence reads stale words nearly everywhere, and a wrong word written on
  purpose is reported once.
- Fused plan on p1 (8 positions): KL against llama.cpp 4.3e-4 on average,
  same top-1 everywhere; same bits as the unfused plan at the three context
  edges (window fills, ring wraps, context ends).
- Fused plan on long1, 1100 and 2048 positions: fingerprints of the logits
  of every position and of the state.
- CPU twin on p1: level 0 against the reference tensor by tensor, the fused
  plan against level 0 bit for bit, the GPU against the twin bit for bit.
- Perplexity on long1 (2047 positions): 4.3287, llama.cpp 4.3302 (default)
  and 4.3290 (fusion off). The engine is as far from the reference as the
  reference's two configurations are from each other.
- Kernel to kernel (same test): a billion words written by one launch and
  read by the next from another CTA, no fence, none stale.
- Four rows per step against single steps (`-Dmax-rows=4
  -Dref-model-rows=4`, not in `check.py` yet): logits of 1100 positions of
  long1 and the state, bit for bit.
- `tools/check.py mutate` breaks the code in five places and wants the
  checks to fail.

## How to work on it

`AGENTS.md` lists the commands. In short: `tools/bench.py build` then
`bench.py ab` to compare two versions (never two first runs), `bench.py
trace` and `tools/budget.py` for where the time is, `-Dclock=true` and
`tools/clock_table.py` for the time of a stage inside its kernel,
`tools/kernels.py` for registers, occupancy, machine code against its
source and where a kernel needs its registers (`pressure`),
`tools/trace_medians.py` for kernel times that a desktop at work on the
card does not move (medians; means are only good at rest), `tools/ptx_same.py COMMIT` to know whether a change left the
kernels as they were (`zig build` alone writes neither `zig-out/*.ptx` nor
the `.cubin` the occupancy is read from: `zig build ptx`, `zig build
sass`). A full rebuild and run is 72 s.

The instruments check each other: on a `-Dclock=true` binary, `bench.py
trace` fits the trace's kernel durations to the clock's cycles (the twelve
sequences fall on one line within 0.20 µs at rest; the clock rate that fits
is 2 % under the one `nvidia-smi` reports in every run, not explained). `bench.py` says when the
card is not at rest (a desktop at work on it cost 13 % on a decode): such
times are not comparable with the others.

Before optimising something: its line in the budget table, an estimate, and
the cheapest measurement that could refute the estimate, made first.

A kernel's median in a trace depends on the run: the same binary gives
`gate_up` at 32.6 us in one process and 33.6 in the next (section 44, not
explained). Two traces of each binary before believing a few percent.

## Leads, with what is known

- **A row more in a pass costs 0.4 single token**, more than half of it
  the experts, which read their weights once per row and per pick. Reading
  each distinct expert of a pass once is slower as built: 131.5 us against
  116.5 on a pass of four rows, 40.9 against 33.3 on one row (medians;
  sections 41 to 43; two patches in `zig-out/bench/`). Tested and not the
  main cause: the table read before the expert's index (7 us of it). Left:
  two CTAs per SM instead of three (10 %), and the CTAs of rows whose
  expert another row reads, which stage and leave.
- **The products of a single step: closed for now.** More CTAs per SM
  (nothing for `attn_dense`, 10 % for `gate_up`, which has its three), the
  loop over rounds (nothing), the weights asked for before the operand is
  staged (2 % on `attn_dense`, not kept): sections 42 to 44. They are at
  59 to 79 % of the bandwidth.
- **Registers.** `tools/kernels.py pressure` shows what a kernel keeps
  alive and where. A loop over rounds that a kernel alone on its grid
  never repeats is gone (`one_round`): the four-sum `attn_dense` holds two
  CTAs per SM instead of one and is 16 % shorter. `attn_proj` is one
  register from a third CTA.
- **Occupancy of the dense products: closed.** CTAs of 14 warps for
  `attn_dense` and `attn_proj` (three per SM instead of two) change nothing:
  +0.010 ms per token for a spread of 0.05, runs in turn at rest
  (2026-11-25; the patch is in `zig-out/bench/`).
- **Scores and values**: 35 % of the bandwidth, 0.40 ms above their floor.
  The three changes of 2026-11-24 (a key read once for its three query
  heads, the weights of the window and the values requesting their keys
  together) gave, in runs in turn at rest, -0.44 ms per token at a full
  window and -0.30 on the mean over the 1100 tokens (section 34).
- **What a stage costs.** Not the first-level cache the barrier's fence
  empties: stages take the same time without the fence, and the results
  are wrong without it (section 33). Still the trips to memory its threads
  make one after the other (section 27).
- **Levels**: 3.72 ms above the floor in 511 launches. A stage costs the
  trips to memory its threads make one after the other (section 27);
  merging stages only removes a barrier, 0.4 to 0.9 µs each (section 28).
  The heaviest single line is the ranking of the experts. About 2.3 ms of
  it is the price of handing a result to the next step through global
  memory, whatever the step computes (estimate, section 45). Not tried: a
  chain of small stages in one CTA, its intermediates in shared memory;
  the attention mix is the chain to try it on.
- **A product that starts during the levels before it**: 3 µs per pair once
  its loads are throttled, perhaps 0.4 to 0.5 ms per token on three pairs
  (section 30). Experimental code in a `git stash`.

## Decisions waiting for the owner

- The megakernel: the overlap it was hoped to buy measured small (section
  30). Not recommended as the next step.
- None on step 7 for now: the decisions of `docs/design/step7.md` were
  taken on 2026-11-25 (see there).

## Known holes

- The grid barrier rests on an argument and on a stress test, not on a
  proof: every thread fences its writes (`membar.gl`) before arriving, a
  CTA's first thread counts arrivals with an atomic and polls with volatile
  loads, and the stage behind reads with ordinary loads. It is not a
  documented release/acquire pattern; the reviews of 2026-11-24
  (`docs/reviews/`) give one, not tried. The barrier's inline assembly
  declares no memory clobber to the compiler.
- On the whole model the tensor-by-tensor comparison with the reference is
  reported, not enforced, and a tap missing from the dump is skipped.

- The CPU twin and the KL cover p1 (8 positions) only; perplexity one
  prompt of 2048 tokens.
- `tools/budget.py` is written for this model and estimates what the KV
  cache reads from the context length.
- Lines annotated by `tools/kernels.py lines` come from a build that orders
  the instructions of one kernel in nine differently from the embedded one.
