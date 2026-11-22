# Target model: Inkling 2 Mini

First model neutrino targets. It was picked as a learning vehicle, not as an end
in itself: it is **latency-bound** on the RTX 3090, so it is exactly the kind of
model where kernel fusion and a persistent megakernel make the difference.

## Why it is a good fusion target

Looped MoE (Thinking Machines, arch `inkling2_loop`): 24 physical layers, the
core `[6, 18)` runs three times with shared weights, so 48 layer visits per
token, each surrounded by many small element-wise operations. llama.cpp launches
~7400 kernels per token and reaches ~18 % of the bandwidth ceiling.

| Engine (single stream, 800-token decode, measured 2026-11-22) | tok/s |
|---|---|
| Bandwidth ceiling (936 GB/s ÷ ~3 GB read per token) | ~300 |
| Realistic ceiling for a perfect engine | ~200-240 |
| Strata 0.2.19 `InkCUDA`, no drafter | 65 |
| llama.cpp b12611 (T=0 / T=1) | 53 / 50 |
| llama.cpp at 21k / 84k context | 45 / 36 |

The first two rows were the starting assumption and are superseded: computed
from the model description bound to the default GGUF (`zig build run -- budget`,
weight and KV reads only, f16 KV, one row), the ceiling is

| Context | Read per token | Ceiling at 936 GB/s |
|---|---|---|
| 1024 | 3.97 GB | 236 tok/s |
| 21 000 | 4.62 GB | 202 tok/s |
| 84 000 | 6.69 GB | 140 tok/s |

The 8 global KV slots cost 32 KiB per context token, which is why throughput
falls with context. Report results as a fraction of the row for their context.

Raw measurements: `~/dev/inference/llamacpp/docs/mesures/ab-inkling.jsonl`.
Speculation pays well here: on llama.cpp, verifying 4 tokens costs 1.6x one.
For contrast, a dense model like Qwen3.8-27B is bandwidth-bound (llama.cpp
already ~65 % of its ceiling), so fusion alone would bring only ~+30 % there.

## Architecture

Facts below come from the GGUF header and llama.cpp; check them against the
references before relying on a number not listed here.

- 24 physical layers; the core `[6, 18)` is looped 3x with shared weights, so 48
  visits per token. Each visit keeps its own KV and conv state.
- Attention: 24 query heads, 8 KV heads, head dim 128. Layers 5, 11, 17, 23 are
  global; the other 20 use a 1024-token sliding window. Global layers 11 and 17
  sit in the loop, so the KV cache has 4 + 2x2 = 8 global slots.
- **No RoPE.** Positions come from a learned relative-position bias.
- MoE: 128 experts, top-8, sigmoid gating, no shared expert.
- Extra per-visit machinery: loop controls (`ctrl_down`, `ctrl_gain`,
  `ctrl_forget`), attn-res block mixing, post-attention and post-FFN short convs
  (state ring of 4), q/k and relative-bias clips, final logit softcap.
- Vocab 200058 (o200k family), padded to 201024 rows in the GGUF. Vision
  through a separate mmproj.
- Quantisation in the official checkpoint (not the GGUF, see "Weights on disk"):
  experts NVFP4 (layers 0-19) and MXFP8 (layers 20-23), dense weights BF16. There is no BF16 master: **NVFP4 is
  the native, lossless format**. Re-quantising experts to another 4-bit format
  adds error; do not do it without measuring KL.
- Ships a DSpark block drafter (block size 8) for speculation.

## Weights on disk

- `~/.local/share/llamacpp-models/inkling-2-mini-UD-IQ4_XS.gguf` (15.7 GB,
  mainline layout, 744 tensors). Default input. Formats read from its header on
  2026-11-22; ten in total, and **no MXFP8** (ggml has no such type):
  - Experts, layers 0-19: NVFP4 as shipped, each tensor with a companion
    per-expert F32 `.scale` tensor (`[128]`) that must be applied on every
    visit (see the #32704 failure below).
  - Experts, layers 20-23, requantised: `ffn_gate_up_exps` is Q5_K (20, 21),
    Q4_K (22), IQ4_XS (23); `ffn_down_exps` is Q5_0 (20-22), IQ4_NL (23).
  - Dense projections: mostly Q8_0, with Q6_K on `attn_q` (1, 18-21, 23),
    `attn_k` (20-23), `attn_gate` (20, 22, 23), `attn_rel` (2, 5, 7, 13, 23),
    and Q5_K on `attn_q` (22).
  - `token_embd` Q8_0, `output` Q6_K (untied head).
  - Small tensors F32 (norms, router, clips, convs, loop controllers); BF16 for
    `attn_sink_proj` and the global layers' `attn_{k,v}_conv_proj`.
- `~/.local/share/llamacpp-models/inkling-2-mini-mmproj-F16.gguf`: vision.
- `~/dev/thirdparty/Strata-data/models/inkling-2-mini/`: Strata's lossless
  SQ-20 build (`.strata` format).

## References

- Reference dumps: `tools/refdump/` and `ref/prompts/`; results and the
  reference's own noise floor in `docs/design/architecture.md` §12. llama.cpp
  configurations differ from each other by a KL of ~1e-3 (plain prompts) to
  ~1e-2 (chat tokens, 2k context): that is the tolerance when comparing to it.
- llama.cpp at `~/dev/thirdparty/cpp/llama.cpp` (build b12611, `690b87d88`):
  `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`. Numerical
  reference. Tools: `build/bin/llama-eval-callback` (dumps intermediate
  tensors), `llama-perplexity`, `llama-bench`.
- Strata engine sources (MIT) at `~/dev/thirdparty/Strata/engine/src/inkling2/`,
  especially `cuda/`: hand-fused CUDA kernels for this exact model. Read them
  for ideas; keep the MIT notice on anything derived from them.
- HF transformers PR #51050: reference implementation in Python.
- Open llama.cpp PRs worth knowing: #32740 (compact bias in flash attention),
  #32752 (chunked mask), #32218 (DSpark).
- Known silent failure: llama.cpp PR #32704, where loop passes 2 and 3 lost their
  per-expert NVFP4 scales and the output turned to gibberish without any error
  (perplexity ~130 instead of ~7.65).
