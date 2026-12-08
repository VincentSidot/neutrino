# Target model: Qwen4-35B-A3B

Second model neutrino targets (and new primary target), proving the engine is
generic across architectures while tackling a modern hybrid-attention MoE with
Hyper-Connections and an offloaded Per-Layer N-Gram Embedding table (PLE /
Engram).

> Status: **GGUF downloaded and inspected (2026-12-08).** Facts marked `[gguf]`
> were read directly from the downloaded Unsloth `UD-IQ4_XS` shards with
> `tools/gguf_list.py --meta`. Exact operator equations remain to be verified
> against the updated local `llama.cpp` source (`qwen4exp`).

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

## Bandwidth ceiling `[est]`

Computed from Shard 1's actual tensor byte sizes (native `IQ4_XS` + `Q4_K`,
single-token decode on `blk.0..39` + head):

- Routed experts (top-8 of 256, 40 layers): **545 MB** (`IQ4_XS` 357 MB + `Q4_K` 189 MB)
- Shared experts + routers (40 layers): **218 MB**
- Hyper-Connections (40 layers): **319 MB**
- DeltaNet projections (30 layers): **795 MB**
- QSA projections + indexer (10 layers): **316 MB**
- PLE projections (`blk.1`): **42 MB** (+ 1.15 KiB host lookup)
- Output head (`Q6_K` + `output_hc`): **422 MB**
- **Weights total**: **~2.66 GB/token** (+ ~0.12 GB DeltaNet state + ~0.04 GB
  sparse QSA KV ≈ **~2.82 GB/token**) → **~330 tok/s ceiling** at 936 GB/s
  (to be replaced by `neutrino budget` once the `.zon` profile is generated).

## Engine work for Lot 2 (confirmed by the GGUF)

1. **Native compact 4-bit kernels** in `src/quant/`:
   - **`IQ4_XS`** (`verbatim`, 4.25 bpw — 10.62 GiB)
   - **`Q4_K`** (`verbatim`, 4.50 bpw — 5.62 GiB)
   - *(Optional / next)* **`Q5_K`** (`attn_qkv_gate` + `token_embd`, 0.87 GB)
     and **`Q6_K`** (`hc_*_up` + `output`, 0.56 GB) to save the last ~0.8 GiB
     of VRAM and ~0.3 GB/tok of traffic.
2. **Multi-shard GGUF** (`split.no` / `split.count`) in `src/weights/gguf.zig`
   and `src/model/profile.zig` (or keeping Shard 1 as the device profile and
   opening Shard 2 directly as the host `mmap` PLE table).
3. **Host-resident (`mmap`) PLE lookup** for `per_layer_token_embd.weight`
   (`IQ4_NL`, 16 rows decoded on CPU per token into a tiny device register).
4. **Reference dumps**: rebuild `tools/refdump/` against the updated local
   `llama.cpp` (`qwen4exp`) and read `src/models/qwen4exp.cpp` (or equivalent)
   for exact Hyper-Connections, DeltaNet, QSA, and PLE equations.
