# State of the engine

The page to read first: what is true **now**, rewritten rather than appended to.
Chronological experiment logs live in `docs/design/architecture.md` (Inkling 2
Mini) and `docs/design/qwen4-notebook.md` (Qwen4-35B-A3B). Last update:
2026-12-13.

## Where the project is

Two architectures run end to end on one **RTX 3090** (sm_86, 24 GB, 936 GB/s,
strict `<= 22 GiB` peak VRAM budget) through the same generic comptime engine:

1. **Qwen4-35B-A3B (`qwen4exp`, Unsloth `UD-IQ4_XS`, active serving target)**:
   40-layer hybrid GDN (30) + PLE/Engram (1, host `mmap`/`io_uring`) + sparse
   top-512 QSA (10) + 256+1 MoE + native MTP (`blk.40`), continuous batching
   up to `8` concurrent slots and `1M` pooled context (`SealKV q4_1` + 2-tier
   pinned host KV), Elastic MoE VRAM (`--auto-vram`), multimodal Free Agent
   Fork & Exact Merge (`/v1/sessions`), batched prefill (`r=1024`), ephemeral
   multimodal vision (`--mmproj`, `Qwen4-35B-A3B-mmproj-BF16.gguf`, `0 MiB`
   VRAM at rest, OpenAI `image_url`), L3 NVMe Merkle CoW disk cold store
   (`--kv-disk-dir`, `--kv-disk-max-gib`), cache lifecycle control
   (`/v1/cache/stats`, `/v1/cache/pin`, `DELETE /v1/cache/namespace/:id`,
   `cache_namespace`/`cache_policy`), OpenAI HTTP/SSE server with tool calling
   and zero-invalidation dynamic `allowed_tools` / `tool_mode` sampler masking,
   embedded Web UI (`/`), and live metrics (`/metrics`).
2. **Inkling 2 Mini (`-Dtarget-model=inkling2_mini`, original target)**: steps
   1–6 closed (`98 tok/s`, `1.65x llama.cpp`); step 7 has bit-exact multi-row
   passes (`-Dmax-rows=4`) and stand-in draft transactions (`docs/design/step7.md`).

## Qwen4-35B-A3B

### Speed (RTX 3090, `phases_graph`, `-Dact-bits=8`, SM ~1905–1975 MHz)

| Workload / Mode | Config | Throughput | Latency | Peak VRAM | vs `llama.cpp` |
|---|---|---|---|---|---|
| Single-token decode (`r=1`, F16 KV) | `p1` (ctx ~76) / `long1` (ctx ~2180) | **`185.6`** / **`167.7 tok/s`** | `5.4` / `6.0 ms` | `20,152 MiB` | **`+28–36 %`** (`136.5` @ ctx 76) |
| Native MTP (`blk.40`, 32k `q8_0` VRAM) | `r=4`, `Q4_K+64k`, `K in {1..3}` | **`241–261`** (`343.4` `long1@256`) | draft `305 us` | `22,103 MiB` | **`+39–47 %`** (`187.4` `tech_en`) |
| 1M ctx single-token (`kv_host`) | `kv_q4_1`, `hot=4096` (512k) / `q8_0` (1M) | **`114.7`** (512k) / **`95.1 tok/s`** (1M) | `8.7` / `10.5 ms` | `21,105–21,308 MiB` | — |
| Multi-client continuous batch (`B=1/2/4/8`) | `1M` pooled (`kv_q4_1+host`, `S=8`) | **`144 / 197 / 305 / 415 tok/s`** | `6.9–19.3 ms/step` | `21,231 MiB` | (`429 tok/s` `B=8` @ 32k VRAM) |
| Batched prefill (`r=1024`, F16 KV) | `1024` / `2048` tok (`max_ctx=4096`) | **`4,591`** / **`4,526 tok/s`** | `223` / `453 ms` | `21,081 MiB` | **`25.2x`** vs `r=1` |
| Batched prefill (`full-1m`, `kv_host+q4_1+elastic`, `IMMA.16832` idx) | `8k` / `76k` / `150k` live (`r=1024`) | **`3,066`** / **`2,837`** / **`2,574 tok/s`** | `2.59 s` / `26.7 s` / `58.2 s` | `21,952 MiB` | 100 % NIAH @ 76k & 150k |
| Live `full-1m --auto-vram` serve (`K<=5` + `Q4_K` MTP + MM Radix) | tech / code-edit / vision repeat | **`227.5`** / **`247.1`** / **`225.3 tok/s`** | MM Turn 2 `ttft 124 ms` (`99 %` hit) | `21,904–22,288 MiB` | `100.0%` MoE hit rate |
| Free Agent Fork / Exact Branch Merge | `2055`-tok sparse (`4` forks) + multimodal (`#70`) | fork **`<= 364 us`** (`974 us` MM) | merge `30.6` / `50.0 ms` | `21,351–22,298 MiB` | 10/10 bit-exact + exact M-RoPE |
| Elastic MoE VRAM (`-Delastic-vram=true`) | `160 x 104 MiB` slabs (`--auto-vram`) | **`171.0 tok/s`** @ 100 % | shrink `-4/-8 GiB` in `51 ms` | `12.9–21.3 GiB` | 32/32 bit-exact |
| Ephemeral Vision (`--mmproj`, `#67`) | Pure-Zig JPEG/PNG + TF32 27L ViT + M-RoPE | `300` tok (`640x488`) | `337 ms` (incl. HtoD) | `0 MiB` at rest (`<= 22 GiB` peak) | KL **`2.07e-3`**, `cos 0.9980` |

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
  `splits=4`) vs single-step `main_gpu` (`Q8_32` IMMA + BF16 WY GDN + FP16 HMMA
  QSA vs `Q8_16` + FP32). Compact MTP draft heads (`Q4_K` / `64k`–`96k`
  shortlist) affect draft acceptance only, never verified output tokens.

### How to run Qwen4

```sh
zig build build-serve -Dprofile=full-1m
./zig-out/bin/neutrino-serve --port 8081 --auto-vram --kv-disk-dir ~/.cache/neutrino-kv --kv-disk-max-gib 24
# Other profiles: solo-32k, solo-1m, low-vram-elastic (`zig build profiles`)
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

`tools/check.py` verifies both models against `tests/fingerprints.json`:

- **Default (`tools/check.py`, or `--model qwen4` / `--model inkling`)**:
  - `zig build lint`, `zig build test` (default + `inkling2_mini`), `test-qwen4-tokenizer`.
  - Inkling: `test-barrier` (1.3B words, 754k barriers, 0 wrong), `p1` fused +
    context edges, `long1@1100`.
  - Qwen4 (`-Dact-bits=8`): `qwen4:p1`, `qwen4:rows4` (4-row bit-exact vs
    single steps), `qwen4:mtp` (native `blk.40` lossless parity on `p1`).
- **`--full`**: adds Inkling `long1@2048` + `p1` CPU twin, and Qwen4
  `qwen4:long1` (2112 sparse top-512), `qwen4:prefill` (`r=256`, KL bounds +
  bit-exact pass-size state sweep `#55`), and `qwen4:scheduler` (Phases 1–5:
  12-client stress, `swapOut`, CoW radix, Free Fork/Merge, cancel/merge `#47`).
- **`tools/check.py mutate`**: 9 mutations (5 Inkling + 4 Qwen4:
  `qwen4-cta-after`, `qwen4-dedup-mask`, `qwen4-page-table`,
  `qwen4-alias-group`), all verified `CAUGHT`.

## How to work on it

See `AGENTS.md` for all commands, build options, and `profiles/`. Key tools:
- `tools/check.py` (correctness & mutations), `tools/bench.py` (`build`, `ab`,
  `trace`), `tools/budget.py`, `tools/kernels.py` (`occupancy`, `pressure`,
  `lines`), `tools/ptx_same.py`, `tools/ticket.py`.
- Use `-Dfast-host=true` (`8.3 s` host rebuild, GPU kernels stay `.ReleaseFast`),
  `-Dstrip=true` (`23.0 s` ReleaseSafe host rebuild), and `--ui-dir src/serve`
  when iterating on `neutrino-serve` or the Web UI (`#64`).

## Open leads, decisions & known holes

### Open leads
- **Multi-arch GPU targets (`#40` sm_61 Pascal, `#41` sm_120 Blackwell)**.
- **Inkling single-CTA level chains**: packing small Inkling level chains
  (`attn_mix_scale..8`) in one CTA's SMEM remains untried (`architecture.md`
  section 45).

### Decisions
- **Megakernel (Inkling & Qwen4)**: not pursued — on sm_86 inside a CUDA graph,
  standalone small kernels (`1.3–3.8 us`) and atomic last-CTA epilogues beat
  grid-barrier sequences (`3–4 us`).
- **Qwen4 precision policy (`#54`)**: `-Dact-bits=8` is the serving baseline
  (matches `llama.cpp` `Q8_1` path, better `long1` ppl than `act-bits=16`,
  `+16 %` decode & `4.6k tok/s` prefill); `-Dact-bits=16` remains default for
  Inkling.

### Known holes
- **Full external audit of Qwen4 kernels (`#57`)**: targeted hazard audit of
  `@min` narrowing, all 8 `ctaAfter` epilogues, radix `@atomicRmw` histograms
  (fixed missing `ld.global.cg.u32` in `qsaIdxHistMultiCta`), SMEM bounds, and
  quant unit tests is complete, but a line-by-line independent read of the
  12,000 lines in `layer.zig` + `prefill.zig` has not been done yet.
- **Inkling grid barrier**: verified by stress test and `barrier-fence` mutation,
  not yet converted to PTX `acq_rel.gpu` release/acquire with explicit memory
  clobbers (`docs/reviews/`).
- **Perplexity coverage**: measured on `long1` (2111 positions) for both models;
  not yet automated across multiple diverse corpora.
