# Target model: Qwen4-35B-A3B

Second model neutrino targets (and new primary target), proving the engine is
generic across architectures while tackling a modern hybrid-attention MoE with
Hyper-Connections and an offloaded Per-Layer N-Gram Embedding table (PLE /
Engram).

> Status: **End-to-end validated, deeply optimized (`phases_graph`, Lot 4c), and
> running native MTP (`blk.40`, Lot 5) speculative decoding (bit-exact against
> neutrino's own `-Dact-bits=8` single-step decode, which sits at `p1` KL
> `7.0–7.6e-3` and `long1` ppl `4.9507` vs `llama.cpp` `4.9170`) on RTX 3090
> (2026-12-08, updated 2026-12-11).** Single-token decode hits **173.9–185.6
> tok/s** (ctx ~76, **+28–36 % faster than `llama.cpp` CUDA `136.5 tok/s`**,
> peak **20,186 MiB**) and **167.7 tok/s** (ctx ~2180 sparse top-512). Native
> MTP (`blk.40`, sharing `token_embd` + `output` with 0 duplication,
> `-Dmax-rows=3`, adaptive `K ∈ {1, 2}` gated on `top1 − top2 ≥ 1.5`, peak
> **20,900 MiB**) hits **208–247 tok/s** across diverse prose/code workloads
> (mean **228.0 tok/s**, **+31.6 % faster than `llama.cpp` MTP `187.4 tok/s`**
> on the exact same prompt) and **274.0 tok/s** on sparse recall at ctx 2048 —
> **100 % bit-exact against neutrino's own `-Dact-bits=8` greedy decode** (see
> `docs/STATE.md` for `-Dact-bits=16` vs `-Dact-bits=8` precision comparison).
> Facts marked `[gguf]` were read directly from the downloaded Unsloth
> `UD-IQ4_XS` shards with `tools/gguf_list.py --meta`, and operator equations
> were verified against `llama.cpp` `4e79b8616` (`src/models/qwen4exp.cpp` and
> `common/speculative.cpp`).

## Weights on disk `[gguf]`

Downloaded via `hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*"`
and symlinked in `~/.local/share/llamacpp-models/`:

- `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`: **911 tensors**, **20.51 GB
  (19.10 GiB)** — 40 backbone layers (`blk.0..39`), global embed/head tensors,
  and 1 embedded MTP layer (`blk.40`, `0.59 GB / 0.55 GiB`).
  - Backbone without `blk.40` (MTP ignored until step 7): **19.91 GB
    (18.54 GiB)**.
- `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`: **1 tensor**, **11.52 GB
  (10.73 GiB)** — `per_layer_token_embd.weight` (`128 x 160003584`, `IQ4_NL`),
  kept on host RAM / NVMe via `mmap` (16 rows read per token = 1.15 KiB/token).

### Format inventory of Shard 1 `[gguf]`

Every format across all 912 tensors already exists in `src/quant/root.zig`
(zero new GGUF tensor types needed):

| Format | Tensors (Shard 1) | Size (GB / GiB) | Where used in backbone (`blk.0..39` + global) |
|---|---|---|---|
| `IQ4_XS` | 80 | 11.41 GB (10.62 GiB) | **100 %** of `ffn_gate_exps` and `ffn_up_exps` (40 layers) |
| `Q4_K` | 40 | 6.04 GB (5.62 GiB) | **100 %** of `ffn_down_exps` (40 layers) |
| `Q5_K` | 48 | 1.46 GB (1.36 GiB) | `attn_qkv_gate` (30 DeltaNet layers, 0.52 GB), `token_embd` (0.35 GB), plus `blk.40` MTP (0.59 GB) |
| `Q8_0` | 302 | 0.88 GB (0.82 GiB) | QSA `attn_{q,k,v,output}`, DeltaNet `ssm_{out,beta_alpha}`, shared experts, `hc_*_down_inject`, `output_hc_*` |
| `Q6_K` | 81 | 0.56 GB (0.52 GiB) | `hc_{attn,ffn}_up` (40 layers), `output.weight` (0.42 GB) |
| `F32` | 335 | 0.09 GB (0.09 GiB) | Norms, routers (`ffn_gate_inp`, `ffn_gate_inp_shexp`), `ssm_{a,conv1d,dt.bias,norm}` |
| `BF16` | 24 | 0.07 GB (0.07 GiB) | `indexer.{q,k}_proj` (11 layers), `blk.1.ple_{key,value}` |
| `F16` | 1 | <0.001 GB | `blk.1.ple_conv1d.weight` (`4 x 8192`) |

Two key consequences for neutrino:

1. **100 % format uniformity across `blk.0..39`**: unlike Inkling (33 code
   variants), the 40 backbone layers reduce to just **3 layer variants**
   (`DeltaNet`, `DeltaNet + PLE` on `blk.1`, `QSA`) plus `Embed`, `Head`, and
   `Advance` (~6 code variants total).
2. **VRAM fit on RTX 3090 (22.0 GiB card limit, ~20.3 GiB usable)**:
   - `IQ4_XS` (10.62 GiB) + `Q4_K` (5.62 GiB) = **87.6 % of the backbone**.
   - Keeping `IQ4_XS` and `Q4_K` in **native compact 4-bit device layouts**
     (no 8-bit expansion) puts the entire 40-layer backbone at **18.54 GiB**
     (or ~19.38 GiB if `Q5_K`/`Q6_K` temporarily stay on the existing 8-bit
     interim layouts), leaving **~0.9–1.7 GiB** under 22 GiB for state + KV.
   - Making `Q5_K` and `Q6_K` native (or decoding `token_embd` `Q5_K` on the
     fly) keeps total weights at **18.54 GiB** (~1.75 GiB headroom for state).

## Architecture `[gguf]`

From the Shard 1 metadata (`general.architecture = qwen4exp`):

- **Layers**: `block_count = 41` (`blk.0..39` main backbone + `blk.40` MTP,
  `nextn_predict_layers = 1`).
- **Dimensions**: `embedding_length = 2048`, `context_length = 1048576`,
  vocab `248320`, `norm_eps = 1e-6`.
- **Hyper-Connections (`mHC`)**:
  - `hyper_connection.count = 4` (4 residual streams → width `4 * 2048 = 8192`),
    `hyper_connection.low_rank = 256`.
  - Every layer has `hc_{attn,ffn}_norm` (`8192`, F32),
    `hc_{attn,ffn}_down_inject` (`8192 x 260`, Q8_0), `hc_{attn,ffn}_up`
    (`256 x 8192`, Q6_K).
  - Final output has `output_hc_norm` (`8192`), `output_hc_down` (`8192 x 256`),
    `output_hc_up` (`256 x 8192`).
- **Hybrid attention (`full_attention_interval = 4`, repeated 10×)**:
  - **Gated DeltaNet (30 layers, `recurrent_layers = True`)**:
    - `ssm.conv_kernel = 4`, `ssm.state_size = 128`, `ssm.group_count = 16`
      (QK heads), `ssm.time_step_rank = 32` (V heads), `ssm.inner_size = 4096`.
    - Tensors: `attn_qkv_gate` (`2048 x 12288`, Q5_K), `ssm_beta_alpha`
      (`2048 x 64`, Q8_0), `ssm_conv1d` (`4 x 8192`, F32), `ssm_a` (`32`),
      `ssm_dt.bias` (`32`), `ssm_norm` (`128`), `ssm_out` (`4096 x 2048`, Q8_0).
    - Fixed recurrent state `[32, 128, 128]` F32 = **2 MiB/layer** → **60 MiB**
      across 30 layers (+ ~3 MiB conv state).
  - **Qwen Sparse Attention / QSA (10 layers, `blk.3, 7, ..., 39`)**:
    - `head_count = 16`, `head_count_kv = 2`, `key_length = value_length = 256`,
      partial RoPE (`rope.dimension_count = 64`, `freq_base = 1e7`,
      `dimension_sections = [11, 11, 10, 0]`).
    - Indexer: `indexer.head_count = 4`, `indexer.key_length = 128`,
      `indexer.top_k = 2048`, `compress_ratios = 4`.
    - Tensors: `attn_q` (`2048 x 8192`, Q8_0 — Q + gate), `attn_k` (`2048 x 512`),
      `attn_v` (`2048 x 512`), `attn_output` (`4096 x 2048`), `attn_{q,k}_norm`
      (`256`), `indexer.q_proj` (`2048 x 512`, BF16), `indexer.k_proj`
      (`2048 x 128`, BF16), `indexer.{q,k}_norm` (`128`).
    - Full KV cache: `20 KiB/token` across 10 layers in F16 (~80 MiB @ 4k ctx,
      ~640 MiB @ 32k ctx).
- **Per-Layer N-Gram Embedding / PLE (Engram) on `blk.1`**:
  - `ple.layers = [1]`, `ngram_size = 3`, `heads_per_ngram = 8` (16 heads total:
    8 bigram + 8 trigram), `ple.conv_kernel = 4`, `embedding_length_per_layer_input = 128`.
  - Metadata provides exact `ple.layer_multipliers`, `ple.head_offsets[16]`,
    `ple.head_vocab_sizes[16]`, `ple.eos_token_id = 248044`,
    `ple.image_token_id = 248056`.
  - Layer 1 tensors: `ple_key` (`2048 x 8192`, BF16), `ple_value`
    (`2048 x 2048`, BF16), `ple_conv1d` (`4 x 8192`, F16),
    `ple_norm_{conv,key,query}` (`8192`, F32).
  - Shard 2 tensor: `per_layer_token_embd.weight` (`128 x 160003584`, `IQ4_NL`,
    11.52 GB) — **host `mmap` only**.
- **Sparse MoE (all 40 backbone layers)**:
  - `expert_count = 256`, `expert_used_count = 8`,
    `expert_feed_forward_length = 512`, `expert_shared_feed_forward_length = 512`.
  - Separate `ffn_gate_exps` (`IQ4_XS`) and `ffn_up_exps` (`IQ4_XS`),
    `ffn_down_exps` (`Q4_K`), plus gated shared expert (`ffn_{gate,up,down}_shexp`
    in `Q8_0` and `ffn_gate_inp_shexp` in `F32`).

## Measured budget, validation & speed (2026-12-08, Lot 4c)

From `zig build -Dtarget-model=qwen4_35b_a3b run -- budget` (all quant formats
native compact — `IQ4_XS`/`Q5_K` verbatim, `Q4_K`/`Q6_K` 0-overhead coalesced
SoA, `Q8_0`, `BF16`, `F16`, `F32`):

- **Weights**: **18.54 GiB** file = **18.54 GiB** device (**0 bytes expansion**;
  `-0.94 GiB` vs Lot 3 interim `Q5_K`/`Q6_K` layouts). Adding `blk.40` MTP
  (`Q5_K`, `+0.55 GiB`) fits easily at `19.09 GiB` device weights.
- **VRAM (1 row, 4k ctx, F16 KV)**: peak **20,186 MiB (19.71 GiB)** on RTX 3090
  including desktop & CUDA context (`-956 MiB` vs Lot 3; 2.3 GiB below the 22
  GiB limit).
- **Bandwidth ceiling (936 GB/s)**: `2.768 GB/tok` (**338 tok/s**) @ ctx 1;
  `2.789 GB/tok` (**336 tok/s**) @ ctx 1024.
- **Correctness (`-Dact-bits=8`, `Q8_1`-style activations)**:
  - `p1` (`test-qwen4`, 8 positions vs `llama.cpp` `cuda_unfused`): **8 / 8**
    top-1; KL mean **`9.368e-3`**, max `2.007e-2` (below `llama.cpp` CPU vs CUDA
    KL mean `9.912e-3`, max `1.987e-2`, `7 / 8` top-1).
  - `long1` (`test-qwen4`, 2112 positions, exercising sparse top-512 QSA at
    `pos 2048..2111`): perplexity **4.9507** (`mean NLL 1.599529`, better than
    16-bit `4.9551` and Lot 4b `4.9519`) vs `llama.cpp` **4.9170** (`mean NLL
    1.592690`); last 16 sparse positions (`2096..2111`): **16 / 16** top-1, KL
    mean **`9.040e-5`**, max `4.610e-4`.
- **Speed (`phases_graph`, `-Dact-bits=8`, 669 launches/token, 678 stages in
  `82 x 64` sequences; `result_output` `Q6_K` at `477.9 µs` = `873 GB/s` =
  `93.3%` of HBM peak)**:
  - **Short context (`p1`, ctx ~76)**: **173.9–174.3 tok/s** (`5.7 ms/tok`, SM
    1975 MHz, 38.5 °C, **52 % of HBM ceiling**) — **+27.7 % ahead of `llama.cpp`
    CUDA** (`llama-bench -p 0 -n 128 -r 3 -ngl 99 -fa 1 -ot 'per_layer_token_embd=CPU' -ot 'blk\.40\.=CPU'`:
    **136.5 tok/s**, `7.33 ms/tok`, SM 1986 MHz, 37.8 °C, peak 19,892 MiB) and
    **7.3×** over Lot 3 unfused (`23.9 tok/s`).
  - **Long context (`long1`, ctx ~2180, sparse top-512 QSA active)**: **167.7
    tok/s** (`6.0 ms/tok`, SM 1970 MHz, 40.9 °C, peak `20,186 MiB`, **50 % of
    HBM ceiling**), **+11.1 tok/s** over Lot 4b (`156.6 tok/s`), **+28.4 %**
    over Lot 4 (`130.6 tok/s`), and **22.9×** over the initial `long1` baseline
    (`136.8 ms/tok`).
  - **Key Lot 4b + 4c wins**:
    - 0-overhead coalesced SoA `Q6_K` & `Q4_K` (`result_output`: `654 → 478 µs`,
      `ffn_moe_shexp_down`: `561 → 401 µs` with 2-wave 4-expert batched loads).
    - Configurable 8-bit `Q8_1`-style activations (`-Dact-bits=8`: `4× dp4a`,
      half SMEM footprint).
    - Deep kernel fusions (`910 → 669` launches, `1383 → 678` stages): 4-CTA
      SMEM `hc_combine_norm_quant`/`hc_norm_quant`, `hc_gate_mix` with 2-stage
      SMEM `prepareAfter` + `ctaAfter` quantization, `gdn_conv_qk_ba` (64 CTAs,
      0 barriers), `gdn_delta_update_sq`, `gdn_out_norm_gated` (32 CTAs),
      single-warp register `moe_topk` (`LOCAL: 0`), `ffn_moe_shexp_gate_up`
      `ctaAfter` quantization, 9-sum `ffn_moe_shexp_down`, warp-parallel
      `qsa_idx_k_store` (`62 → 25 µs`), `qsa_idx_q_norm_rope` (`40 → 34 µs`),
      18-CTA `qsa_qk_norm_rope_kv` (`88 → 43 µs`), and **GQA 8:1 shared-KV
      FlashDecoding** (`qsa_flash_split` 8-cell SMEM tile + `ex2.approx.ftz.f32`
      + `qsa_flash_reduce` gate/quant: **`295 → 119 µs`** at ctx 1024, **2.48×**).

## Native MTP (`blk.40`) speculative decoding (2026-12-08, Lot 5)

- **Architecture**: `src/models/qwen4_mtp.zig` (`qwen4_mtp`) loads only the 30
  private `blk.40.*` tensors (`593 MB`, all 17 matrices in `Q5_K`) and borrows
  `token_embd.weight` (`350 MB`) and `output.weight` (`417 MB`) directly from
  the backbone's device buffer via generic `resolve.Options.shared` +
  `Layout.fillShared` + `Engine.initShared` (**0 bytes duplicated**).
- **Fast path**:
  - Zero-copy DeltaNet rollback (`max_rows`-slot `ssm_state` ring on
    `setPosition`), fused multi-row `gdnDeltaUpdateSq`, coalesced 5-load
    `rowLoadQ6`/`rowLoadQ5`, and causal intra-pass conv reads (verified
    **bit-exact** across 2112 sparse positions at `rows = 4`: `1.82×` single-step
    time).
  - Deterministic 2-stage on-device `argmax` (`top1`, 4–16 B DtoH instead of
    1–4 MB logits), GPU-only `copyDtoDAsync` for `res_hc → mtp_h`, read-only
    Linux `mmap` for host PLE Shard 2 (`340 µs → 10 µs`), and a no-head CUDA
    graph prefix (`catchup_launches`) for teacher-forced MTP KV sync.
  - All `qwen4_mtp` kernels assemble with **`STACK: 0`, `LOCAL: 0`**.
- **Measured performance (`zig build test-qwen4-mtp -Dact-bits=8 -Dmax-rows=3 -Dmtp-prompt=sweep`, 192 gen tokens, 100 % bit-exact vs own `-Dact-bits=8` single-step decode; `p1` KL `7.0–7.6e-3`, `long1` ppl `4.9507` vs `llama.cpp` `4.9170`)**:
  - **Optimal policy**: **`-Dmax-rows=3` + adaptive `K ∈ {1, 2}` (`top1 − top2 ≥ 1.5`)**
    strictly beats static `K=1`, `K=2`, and `K=3` on every workload (static `K=3`
    loses because single-step-trained `blk.40` drops to `17–41 %` on `d3` vs
    `> 51 %` breakeven, and `-Dmax-rows=4` adds `~2 %` SMEM tax + `72 MiB` VRAM).

| Mode / Workload | `d1` / `d2` acc | `k_avg` / `commit` | GPU tok/s | Peak VRAM | Clock / Temp |
|---|---|---|---|---|---|
| Baseline (`rows=1`, `max-rows=1`) `p1` / `long1` | — | `0` / `1.00` | `174.3` / `167.7` | `20,186 MiB` | `1975 MHz` / `39 °C` |
| **Adaptive `K∈{1,2}` (`m≥1.5`) — `tech_en`** | `89 %` / `68 %` | `1.75` / `2.40` | **`258.3 tok/s`** | `20,900 MiB` | `1912 MHz` / `57.4 °C` |
| **Adaptive `K∈{1,2}` (`m≥1.5`) — `code_zig`** | `84 %` / `68 %` | `1.78` / `2.37` | **`252.9 tok/s`** | `20,900 MiB` | `1912 MHz` / `57.4 °C` |
| **Adaptive `K∈{1,2}` (`m≥1.5`) — `story_fr`** | `67 %` / `58 %` | `1.63` / `2.04` | **`224.6 tok/s`** | `20,900 MiB` | `1912 MHz` / `57.4 °C` |
| **Adaptive `K∈{1,2}` (`m≥1.5`) — `long1@256`** | `71 %` / `61 %` | `1.58` / `2.06` | **`227.5 tok/s`** | `20,900 MiB` | `1912 MHz` / `57.4 °C` |
| **+ `-Dmtp-head-q4k=true` (248k `Q4_K`, 0 bias) — `tech_en` / mean** | `90 %` / `69 %` | `1.77` / `2.43` | **`268.6` / `247.0`** | `21,172 MiB` | `1899 MHz` / `57.9 °C` |
| **+ `-Dmtp-draft-vocab=98304` (96k prefix, 0 VRAM) — `tech_en` / mean** | `89 %` / `67 %` | `1.76` / `2.40` | **`275.2` / `254.2`** | `20,900 MiB` | `1934 MHz` / `45.9 °C` |
| **+ `-Dmtp-ple=direct` (0-RAM NVMe `io_uring` QD=16 + overlap) — `tech_en` / mean** | `89 %` / `67 %` | `1.76` / `2.40` | **`264.0` / `245.2`** (wall) | `20,900 MiB` | `1927 MHz` / `56.8 °C` |
| **Static `K=2` — `long1@2048` (sparse recall)** | `100 %` / `100 %` | `2.00` / `3.00` | **`274.0 tok/s`** | `20,900 MiB` | `1887 MHz` / `49.2 °C` |
| `llama.cpp` MTP `K=1` / `K=2` (`tech_en`) | native `draft-mtp` | — | `163.3` / `187.4` | `20,810 MiB` | `1960 MHz` / `46.5 °C` |

## Lot 6 — QSA Access Patterns & Offline 2-Tier KV Simulation (#6)

Captured on RTX 3090 via `zig build trace-qsa` (`tests/qwen4_qsa_trace.zig`) and
analyzed by `tools/qsa_sim.py` on a real **24,576-token** prompt (`6,144` 4-token
pools from repo docs + Zig kernels) followed by **256 greedy decode steps** across
all 10 backbone QSA layers (`blk.3, 7, ..., 39`) + `blk.40` MTP (`vram=21,710 MiB`,
prefill `410.9 tok/s` at 24k ctx):

- **Churn & persistence (4-token pooled QSA vs Intel token-level DSA ~55% / 1.82 steps)**:
  - Backbone mean churn (`t-1 → t`): **`36.45 %`** (`186.6` new blocks/step/layer),
    mean persistence **`2.74 steps`** (deepest layer `blk.39`: `30.36 %` / `3.26 steps`;
    `blk.40` MTP: `34.60 %` / `2.87 steps`).
- **Working-set size (10 backbone QSA layers)**:
  - 10 steps: `1,142` blk/lyr (`18.6 %` of ctx, `47.4 MiB` in `q8_0`)
  - 50 steps: `3,151` blk/lyr (`51.3 %` of ctx, `130.8 MiB` in `q8_0`)
  - 200 steps: `4,390` blk/lyr (`71.4 %` of ctx, `182.2 MiB` in `q8_0`)
- **Inter-layer overlap**:
  - 10×10 backbone off-diagonal mean: **`48.4 %`** (vs Intel DSA `36 %`).
  - Adjacent QSA layers mean: **`61.7 %`** (peaking at **`72.0 %`** for `blk.27 ↔ blk.31`).
  - `blk.40 (MTP) ↔ blk.39` same-step: **`60.1 %`**; predictive `blk.40(t) → backbone(t+1)`: **`45.0 %`**.
- **Multi-row MTP union amortization** (`|⋃_{t=1..K} Ω_t|` per QSA layer):
  - `K=2`: `700.3` blk (`68.4 %` of `2×512`, `350.1` blk/tok)
  - `K=3`: **`840.4` blk (`54.7 %` of `3×512`, `280.1` blk/tok — `1.83×` amortization)**
  - `K=4`: `957.6` blk (`46.8 %` of `4×512`, `239.4` blk/tok — `2.14×` amortization)
- **Offline 2-tier KV cache simulator** (10 backbone QSA layers, PCIe 4.0 x16 = `25 GB/s`, `q8_0 = 4.25 KiB/blk/lyr`, `4-bit = 2.125 KiB/blk/lyr`):

| Cache (% ctx) | Blk/lyr | Policy | Hit % | Miss/tok (10L) | PCIe `q8_0` | PCIe `4-bit` |
|---|---|---|---|---|---|---|
| `12.5 %` (≈256 MiB @ 192k) | `768` | **LRU** | **`71.09 %`** | `1,480.2` | **`0.258 ms`** | `0.129 ms` |
| `12.5 %` | `768` | LFU | `57.68 %` | `2,166.8` | `0.377 ms` | `0.189 ms` |
| `12.5 %` | `768` | Belady OPT | `84.43 %` | `797.1` | `0.139 ms` | `0.069 ms` |
| `25.0 %` (≈512 MiB @ 192k) | `1,536` | **LRU** | **`86.88 %`** | `671.5` | **`0.117 ms`** | `0.058 ms` |
| `25.0 %` | `1,536` | LFU | `79.66 %` | `1,041.2` | `0.181 ms` | `0.091 ms` |
| `25.0 %` | `1,536` | Belady OPT | `92.76 %` | `370.7` | `0.065 ms` | `0.032 ms` |
| `50.0 %` (≈1 GiB @ 192k) | `3,072` | **LRU** | **`94.89 %`** | `261.8` | **`0.046 ms`** | `0.023 ms` |

- **Go / No-Go conclusions for `#8`–`#12`**:
  - **`#9` (2-tier VRAM + pinned host RAM KV, 250k–1M ctx) — STRONG GO**: plain per-layer **LRU** beats LFU by `+7–13 pp`, sits within `~6 pp` of Belady OPT, and requires only **`0.12–0.26 ms/tok`** of PCIe 4.0 bandwidth in `q8_0` (easily overlapped with the 3 GDN layers between QSA layers).
  - **`#8` (4-bit SealKV) — OPTIONAL**: not needed for PCIe bandwidth (`q8_0` is already `< 0.26 ms/tok`); only useful to extend 100 %-VRAM context to `>= 64k`.
  - **`#10` (Predictive prefetch) — LOW PRIORITY**: adjacent-layer overlap (`61.7 %`) gives a free prefetch hint from layer `L` to `L+4` if ever needed.
  - **`#11` (Exact hybrid prefix caching + GDN checkpoints) — HIGH UX PRIORITY**: 24k prefill currently takes `59.8 s` (`410.9 tok/s` due to quadratic QSA indexing); prefix caching cuts multi-turn TTFT to `< 0.5 s`.

## Lot 6 — Bit-Exact Two-Tier VRAM LRU + Pinned Host RAM KV (256k–1M ctx, #9)

Implemented via generic `-Dkv-host=true` (zero-copy `CU_MEMHOSTALLOC_DEVICEMAP`
host-RAM backing store for `.kv_full` in `src/runtime/layout.zig` and
`src/engine/root.zig`), `O(n_pools)` bit-exact IEEE-754 radix top-512
`qsa_idx_select` (`src/blocks/qwen4/layer.zig`, also shared by `prefill.zig`),
and a GPU-resident 4-way set-associative LRU VRAM hot cache (`-Dkv-hot-blocks=N`,
`qsa_kv_fill` non-blocking per-set `cmpxchg`, rollback-safe and multi-row safe,
100% CUDA Graph compatible).

Verified on RTX 3090 via `zig build test-qwen4-kv2tier` (`-Dmax-rows=1 -Dact-bits=8 -Dkv-q8-0=true`, `max_ctx = 1,048,640`):

- **100 % bit-exactness (`long1`, 2112 sparse tokens)**: all three modes
  (`in-VRAM`, `kv-host=true kv-hot-blocks=0`, `kv-host=true kv-hot-blocks=2048`)
  produce the exact same 64-bit logit fingerprint **`0xc8e95c311558e56e`**
  (`16/16 top-1`, `KL mean = 6.145e-5`, `max = 2.478e-4`).
- **Memory at 1M context (`max_ctx = 1,048,640`)**:
  - `kv-hot-blocks=2048` (+85 MiB VRAM LRU): **`21,014 / 24,122 MiB` (20.52 GiB < 22 GiB)** VRAM (`vram_state = 479 MiB`) + **`10,880 MiB`** pinned host RAM.
  - `kv-hot-blocks=0` (pure zero-copy): **`20,928 / 24,122 MiB`** VRAM (`vram_state = 393 MiB`) + **`10,880 MiB`** pinned host RAM.

| Context | Zero-copy (`hot=0`, 1-CTA select) | 2-tier LRU (`hot=2048`, 1-CTA select) | **2-tier LRU + 164-CTA score + 64-CTA radix select** | Speedup vs 1-CTA |
|---|---|---|---|---|
| `2,048` | `11.01 ms/tok` (`90.8 tok/s`) | `9.13 ms/tok` (`109.6 tok/s`) | **`8.64 ms/tok` (`115.8 tok/s`)** | **`+5.7 %`** |
| `32,768` | `10.47 ms/tok` (`95.5 tok/s`) | `9.22 ms/tok` (`108.5 tok/s`) | **`8.61 ms/tok` (`116.1 tok/s`)** | **`+7.0 %`** (`0.0 %` vs 2k) |
| `262,144` (256k) | `13.99 ms/tok` (`71.5 tok/s`) | `12.45 ms/tok` (`80.3 tok/s`) | **`9.51 ms/tok` (`105.2 tok/s`)** | **`+31.0 %`** |
| `524,288` (512k) | `15.94 ms/tok` (`62.7 tok/s`) | `14.99 ms/tok` (`66.7 tok/s`) | **`9.83 ms/tok` (`101.7 tok/s`)** | **`+52.5 %`** |
| **`1,048,576` (1M)** | `23.07 ms/tok` (`43.3 tok/s`) | `22.14 ms/tok` (`45.2 tok/s`) | **`10.52 ms/tok` (`95.1 tok/s`)** | **`+110.4 %` (`2.10×`)** |

## Lot 6 — Exact Hybrid Prefix Caching (`#11`)

Implemented in `src/serve/prefix_cache.zig` and wired into `Qwen4Session`
(`src/serve/session.zig`), `src/serve/http.zig` (`timings.cached_tokens`), and
`src/serve/ui.html`:

- **Token-ID radix tree + host-RAM checkpoint pool** (default `2 GiB` LRU leaf
  eviction, **0 extra VRAM**):
  - Fixed recurrent checkpoint (`~66.7 MiB`: 30 active GDN `ssm_state` ring slots
    + 30 `ssm_conv` + `ple_conv` + 11 QSA `idx_k` raw rings + MTP `prev_h`).
  - Copy-on-write delta QSA `kv` + pooled `idx_k` slices per tree edge
    (`[kv_start .. L)`), sharing 100 % of parent KV bytes across branches.
  - 3-tier reuse path: Tier 1 live in-place continuation (`0 ms` restore),
    Tier 2 live-lineage GDN restore (skips KV copy), Tier 2 cross-conversation
    full GDN + delta KV chain restore.
- **Verified on RTX 3090 (`zig build test-qwen4-prefix-cache`, 32k `q8_0` + `r=64` prefill + MTP)**:
  - **100 % bit-exact** greedy continuation on `2055`-token sparse QSA cold vs
    cross-conversation restored, and on `4096`-token live-lineage vs
    cross-conversation restored (`516 MiB` host RAM for 7 checkpoints).
  - **Branch B (live-lineage hit, `4096/4116 tok` cached)**: TTFT `6,124.6 ms → 100.4 ms` (**`61.0×`** speedup).
  - **Branch B (cross-conv hit, `4096/4116 tok` cached)**: TTFT `6,124.6 ms → 111.6 ms` (**`54.9×`** speedup).
  - **Conv A2 (cross-conv follow-up, `4119/4132 tok` cached)**: TTFT `6,181.7 ms → 82.3 ms` (**`75.1×`** speedup).

## Lot 5-speed2 — 100 % Lossless Decode Sprint (300+ tok/s)

Measured on RTX 3090 with **32k full-VRAM `q8_0` context** (`-Dmax-ctx=32768 -Dkv-q8-0=true -Dact-bits=8 -Dmtp-head-q4k=true`, 100 % bit-exact greedy parity against own single-step decode — `long1` ppl `4.9384` vs `llama.cpp` `4.9170`, peak VRAM `<= 22,103 MiB < 22 GiB`, SM `1905–1950 MHz`, `62–70 °C`):

- **Coalesced SoA `IQ4_XS` repacking + dual-load pipelining** (`src/quant/iq4.zig`, `0` extra VRAM, bit-exact): contiguous `qs` (`LDG.E.128`) + contiguous 8-byte `headers`; `rowPartsXsPair` overlaps `gate` + `up` loads (`REG: 54 → 52`, `STACK: 0`).
- **SM wave-tail balancing & HC parallelization** (`src/blocks/qwen4/layer.zig`): `moeAndShexpDown` `256 → 164 CTAs × 13 warps` (`2` CTAs/SM exact, `-36 %` SMEM staging), `hc_down` `260 → 80 CTAs × 13 warps` (`1` CTA/SM exact), `hc_gate_mix` parallel `prepareAfter` (`REG: 47 → 44`), QSA short-context single-launch radix select (`-20` launches at `max_ctx <= 32768`).
- **Fused `catchup + draft_0` in `MtpHead` + zero-sync async staging** (`src/engine/root.zig`, `tests/qwen4_mtp.zig`, `src/serve/session.zig`): `MtpHead` reads `res_hc[rows - 1]` so deferred KV catch-up fuses into `draft_0` (`c = 0.00 ms`, `-1` 600 MB `blk.40` read/step); `setStepAsync` / `writeRowsAsync` + async D2H `readInts` cut `draft` from `397.5 → 305.1 µs` (`64k` draft vocab).

| Workload (`32k q8_0` VRAM) | Baseline (`HEAD e09190e`, `r=3`, `96k`) | Optimized (`r=3`, `96k`) | **Optimized (`r=4`, `64k`, `K∈{1..3}`)** |
|---|---|---|---|
| `mtp draft` (`r=1`, ctx 256) | `397.5 µs` | `361.2 µs` | **`305.1 µs`** |
| `tech_en` (best policy) | `245.5 tok/s` (`dyn2.5+pl4`) | `259.8 tok/s` (`K=2`) | **`260.5 tok/s`** (`dyn m>=2.5`, `d3=83%`) |
| `code_zig` (best policy) | `242.9 tok/s` (`dyn m>=1.5`) | `252.6 tok/s` (`dyn m>=1.5`) | **`251.9 tok/s`** (`dyn m>=2.5/3.5`) |
| `story_fr` (best policy) | `227.6 tok/s` (`dyn m>=2.5`) | `232.5 tok/s` (`dyn m>=2.5`) | **`241.5 tok/s`** (`dyn m>=3.5`, `d3=80%`) |
| `long1@256` (pure MTP) | `291.9 tok/s` (`K=2`) | `298.1 tok/s` (`K=2`) | **`323.9 tok/s`** (`K=3`, `gpu 327.4`) |
| `long1@256` (`dyn2.5+pl4`) | `304.8 tok/s` | `312.2 tok/s` | **`343.4 tok/s`** (`gpu 343.8`, `2.30×`) |

## Lot 7 — Batched Prefill Optimization (`1,763–1,794 tok/s` @ `r=256`)

Measured on RTX 3090 (`-Dmax-rows=4 -Dact-bits=8 -Dmtp-head-q4k=true -Dmtp-draft-vocab=65536 -Dkv-q8-0=true -Dmax-ctx=32768`, SM `1920 MHz`, `71.3 °C`, peak VRAM `21,991 / 24,122 MiB = 21.48 GiB < 22 GiB`, **100 % top-1** on all lengths, `2112 tok sparse KL = 2.353e-5`, `STACK: 0` on all hot kernels):

- **Coalesced `LDG.E.128` + XOR-swizzled warp SMEM**: `moePrefillGateUp` (`IQ4_XS`, 4 warps/CTA, preloaded coalesced block headers via `shfl.sync.idx`: `27.6 → 10.2 ms` @ `r=64` = ~938 GB/s effective GDDR6X ceiling, `tile_t=16` for `r>=128`, `REG: 63`), `moePrefillDown` (`Q4_K`, `REG: 48`), `linear_attn_out` & `attn_output` (`Q8_0`, `tile_t=64`, `REG: 60`).
- **L2 vs HBM GEMM regimes**: grid-parallel token tiles for L2-resident projections (`hc_down_inject`, `gdn_ba`, `qsa_k/v`, `shexp_down`, `shexp_gate_up`, zero-bank-conflict `prefillFloatGemm`: `ffn_moe_logits` `4.15×`, `indexer_k_raw` `10×`); `tile_t=64` single-pass for HBM-bound `gdn_qkvz` (`Q5_K`, `REG: 48`) and `qsa_q` (`Q8_0`, `REG: 48`).
- **Fusion & parallelism**: Tensor Core `IMMA.8816` `hc_gate_mix` with fused `cur` quantisation (`-80` launches/chunk, `REG: 54`), `dp4a.s32.s32` 4-split `qsaFlashSplit`, 164-CTA shared-`idx_k` `qsaIdxScorePrefill`, token-parallel `gdn_conv_prefill` (`4.13×`) & `qsa_idx_k_store` (`20×`), SMEM-staged `moeGroupByExpert`, and zero-sync async MTP catch-up.

| Prompt length | Baseline (`r=4`) | Initial batched (`r=64`) | Optimized (`r=64`) | Optimized (`r=128`) | **Optimized (`r=256`, `187 MiB` regs)** | **+ MTP catch-up (`r=256`)** |
|---|---|---|---|---|---|---|
| `256 tok` | `376.3 tok/s` (`680 ms`) | `749.8 tok/s` (`341 ms`) | `1,345.9 tok/s` (`190 ms`) | `1,617.2 tok/s` (`158 ms`) | **`1,749.7–1,794.3 tok/s`** (`143–146 ms`, **`4.80×`**) | **`1,515.8 tok/s`** (`169 ms`) |
| `1024 tok` | `371.7 tok/s` (`2755 ms`) | `730.1 tok/s` (`1403 ms`) | `1,359.3 tok/s` (`753 ms`) | `1,642.2 tok/s` (`624 ms`) | **`1,762.6–1,786.0 tok/s`** (`573–581 ms`, **`4.83×`**) | **`1,535.9 tok/s`** (`667 ms`) |
| `2048 tok` | `366.9 tok/s` (`5582 ms`) | `728.3 tok/s` (`2812 ms`) | `1,268.7 tok/s` (`1614 ms`) | `1,584.4 tok/s` (`1293 ms`) | **`1,705.6 tok/s`** (`1201 ms`, **`4.65×` / `2.34×` vs init**) | **`1,481.2 tok/s`** (`1383 ms`) |

## Lot 6 — SealKV 4-bit QSA KV (`#8`) & Coalesced 2-Tier Fill (`#10`)

### `#8` — SealKV 4-bit QSA KV (`-Dkv-q4-1=true`, `RHT256 + q4_1 blk32 + Sink16`)

Offline evaluation (`tools/sealkv_sim.py` on real 2112-token `long1` QSA F16 `Q/K/V` across all 10 QSA layers) selected **`RHT256 + asymmetric q4_1 (blk=32) + 16-token F16 sink`** (`160 B/head` = **`3.20×`** smaller than F16, **`1.70×`** smaller than `q8_0`; `Mean RelL2 = 0.0501`, `Max RelL2 = 0.1105`, beating Plain `Q4_1` `0.1595`, `RHT256+Q4_0` `0.1540`, `RHT256+Gauss4` `0.1499`, and 3-bit `0.42–0.48`).

- **Zero inner-loop RHT overhead** (`src/blocks/qwen4/sealkv.zig`, `layer.zig`, `prefill.zig`): orthogonal `RHT256` (`H_256 D`) runs once per token via warp butterflies in `qsa_qk_norm_rope_kv` (`REG: 56, STACK: 0`), `qsa_flash_split` unpacks `q4_1` once during cooperative SMEM load (8× amortized across GQA heads, unified with `kv_sink` `320 KiB` VRAM, `REG: 64, STACK: 0`), and `qsa_flash_reduce` applies `invRht256` once per head (`REG: 39, STACK: 0`).
- **Quality & memory verified on RTX 3090**:
  - `long1` (2111 tok): **`ppl = 4.9823`** (`mean_nll = 1.605894`, `+0.64 %` vs F16 `4.9507`), **`16/16 top-1`**, sparse `KL mean = 1.019e-4` (`r=1`) / `1.342e-4` (`r=3`).
  - **16,476-tok NIAH retrieval (50 % depth)**: **100 % exact verbatim passkey recall** (`"NEUTRINO-SEAL-74921"`).
  - **Prefix cache (`test-qwen4-prefix-cache`)**: **100 % bit-exact** on `2055` sparse + `4096` cross-conv (`61–80×` TTFT speedup, **`294 MiB`** vs `516 MiB` in `q8_0`, `-43 %`).
  - **1M context (`max_ctx = 1,048,576`, `hot=4096`)**: **`6,400 MiB`** host RAM (`-4.48 GiB` vs `q8_0` `10,880 MiB`), **`21,308 / 24,122 MiB`** VRAM (`< 22 GiB`), **`123.2 / 127.0 / 119.6 / 114.7 tok/s`** at `2k / 32k / 256k / 512k` (`+9.4 %` to `+13.7 %` faster than `q8_0` `hot=2048`).

### `#10` — Predictive KV Prefetch Study & Coalesced Multi-Row `qsaKvFill`

Offline simulation (`tools/kv_prefetch_sim.py` on `zig-out/bench/qsa_trace_24k.bin`):
- **Speculative prefetch refuted** (confirming WiSP arXiv:2606.21868): `adj-layer blk.(l-4)->l` gave only `+0.52 %` hit rate at `top-128` (`-0.002 ms`) and polluted cache at `top-512` (`-3.9 %`); spatial `b±1` (`13.8 %` useful) and `blk.40(t)->blk.l(t+1)` (`14–26 %` useful) both hurt hit rate.
- **Root bottleneck fixed**: non-blocking `cmpxchg` in `qsaKvFill` caused **`34.7–56.2 %`** set-collision false PCIe misses at `r=1` and **`72.3–87.8 %`** at `r=3..4`. Adding a **lock-free same-step pinned-hit fast path + bounded `nanosleep.u32 64` retry** eliminates false misses and coalesces duplicate MTP block fills with **`0` extra VRAM** and **100 % bit-exactness** (`pos2111_fp = 0x5aa27db34cef4c9e` on `q4_1`, `0x4cb6a77e3817c356` on `q8_0`).

| Config (`128k`, `hot=1024`, SM `1950 MHz`, `60–62 °C`) | `r=1` | `r=2` | **`r=3`** | Host KV (`128k` / `1M`) |
|---|---|---|---|---|
| `q4_1` pre-`#10` (A/B mean) | `8.81 ms` (`113.5 tok/s`) | `11.03 ms` | `13.55 ms` | `800 MiB` / `6,400 MiB` |
| **`q4_1` + `#10` (A/B mean)** | `8.86 ms` (`112.9 tok/s`) | **`10.39 ms` (`+6.2 %`)** | **`12.07 ms` (`+12.3 %`, `-1.48 ms`)** | `800 MiB` / `6,400 MiB` |
| `q8_0` + `#10` | `9.13 ms` (`109.6 tok/s`) | `11.17 ms` | `13.21 ms` | `1,360 MiB` / `10,880 MiB` |
| `q4_1` pre-`#10` → **`q4_1` + `#10`** @ `2k / 32k` | `8.84→8.65` / `8.65→8.51` | `11.25→10.11` / `10.81→9.88` | **`13.47→11.36` (`+18.6 %`)** / **`13.16→11.59` (`+13.5 %`)** | — |

## Lot 8 — Paged Multi-Client `1M` Context (`#24`) & `B = 1..8` Batched Decode (`#25`)

Verified on RTX 3090 via `zig build test-qwen4-multiclient` (`-Dmax-rows=8 -Dmax-slots=8 -Dprefill-rows=32 -Dact-bits=8 -Dkv-q4-1=true`, SM `1950 MHz`, `55–59 °C`, **32/32 100 % bit-exact** across 8 concurrent clients at staggered positions including 2 sparse `> 2048` clients sharing 32 CoW pages, 2 CoW free forks in `340 µs`, and scrambled/reversed physical pages):

### `nsys` per-kernel `B = 8` optimization (`1M` pooled ctx, `31` steady-state steps)

| Hot kernel (`B = 8`, `1M` ctx) | Calls/step | Before (`mc_b8`) | **After (`mc_b8_opt`)** | Optimization |
|---|---|---|---|---|
| `ffn_moe_shexp_gate_up` (`IQ4_XS`) | `40` | `5.55 ms` (`STACK: 64`) | **`4.10 ms` (`STACK: 0`, `-1.45 ms`)** | Direct `.run` reducing only active `row_mask` bits (~1.3/8 rows) |
| `gdn_proj` + `qsa_qkv` (`prim.gemvSet`) | `40` | `2.77 ms` (`1 CTA/SM`) | **`2.47 ms` (`3 CTAs/SM`, `-0.30 ms`)** | `8`-warp CTAs (`256` threads) raising SM occupancy `+50 %` |
| `output.weight` (`prim.gemv`) | `1` | `1.45 ms` (`1 CTA/SM`) | **`1.22 ms` (`3 CTAs/SM`, `-0.23 ms`)** | `8`-warp CTAs (`256` threads) raising SM occupancy `+50 %` |
| `ffn_moe_shexp_down` (`Q4_K`) | `40` | `2.58 ms` | **`2.45 ms` (`SHARED: 800 B, STACK: 0`)** | L2-direct SMEM-free activation reads (`max_rows > 4`) |
| **Total GPU kernel time/step** | — | `21.64 ms` | **`19.56 ms` (`-2.08 ms`)** | — |

### Multi-client `phases_graph` decode throughput (`B = 1..8`, `1950 MHz`)

| Config | VRAM (`<= 22 GiB`) | Host KV | `B = 1` | `B = 2` | **`B = 4`** | **`B = 8`** |
|---|---|---|---|---|---|---|
| `1M` pooled ctx (before `#25` tuning) | `21,231 MiB` (`20.73 GiB`) | `6,400 MiB` | `131.5 tok/s` (`7.60 ms`) | `178.8 tok/s` (`11.19 ms`) | `274.3 tok/s` (`14.58 ms`) | `373.3 tok/s` (`21.43 ms`) |
| **`1M` pooled ctx (after `#25` tuning)** | **`21,231 MiB` (`20.73 GiB`)** | `6,400 MiB` | **`144.3 tok/s`** (`6.93 ms`) | **`196.9 tok/s`** (`10.16 ms`) | **`305.1 tok/s`** (`13.11 ms`, `76.3/cli`) | **`415.4 tok/s`** (`19.26 ms`, `51.9/cli`, **`+11.3 %`**) |
| **`32k` in-VRAM (`kv=q4_1`)** | **`21,009 MiB` (`20.52 GiB`)** | `0 MiB` | **`144.6 tok/s`** (`6.92 ms`) | **`204.9 tok/s`** (`9.76 ms`) | **`316.0 tok/s`** (`12.66 ms`, `79.0/cli`) | **`429.0 tok/s`** (`18.65 ms`, `53.6/cli`) |

## Next steps

1. **Lot 6 — KV cache compression & host RAM offload**: reduce QSA KV VRAM
   pressure for long contexts (`>= 32k`) and test RAM offload strategies.
2. **Default target switch**: make `qwen4_35b_a3b` the default `-Dtarget-model`
   once long-context fingerprints are locked in `tests/fingerprints.json`.
