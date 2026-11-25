# Inkling 2 Mini's drafter (DSpark)

The model's own block drafter, for speculative decoding (roadmap step 7,
`docs/design/step7.md`, lot E). This page is what is known before any of it
is written here: what the file holds, what it computes, what it needs from
the target, what it should cost on this engine, and the order of work
proposed. Written 2026-11-26. Nothing of it is implemented.

Two kinds of statements, kept apart:

- **From the file**, read with `tools/gguf_list.py`: certain.
- **From llama.cpp's code** (`~/dev/thirdparty/cpp/llama.cpp-dspark`, commit
  `244640b7f26e`, the drafter from PR #32218), read by a reader agent with
  file and line references and not checked line by line here: to be
  confirmed by the reference dumps, tensor by tensor, like the model's
  blocks were.

## The file

`~/.local/share/neutrino/drafter/dspark-Inkling-2-Mini-Q8_0.gguf`, 503.9 MB,
from `unsloth/Inkling-2-Mini-GGUF` (the vendor's original is
`mtp.safetensors`, 636 MB in BF16, in `thinkingmachines/Inkling-2-Mini`).
Architecture `dflash`, 58 tensors.

| key | value |
|---|---|
| blocks | 3 |
| width, feed-forward | 2304, 9216 |
| heads, KV heads, head dimension | 24, 8, 128 |
| RoPE | 128 dimensions, base 1e6 |
| RMS epsilon | 1e-6 |
| sliding window | 1025, on blocks 0 and 2; block 1 sees every position |
| block size | 8 |
| target layers | 5, 23, 41, 48 |
| final logit softcap | 30 |
| Markov context | yes; confidence head: no; sample from anchor: no |

Per block (16 tensors): `attn_q` (2304 to 3072), `attn_k`, `attn_v`,
`attn_k_ctx`, `attn_v_ctx` (2304 to 1024 each), `attn_output` (3072 to
2304), `ffn_gate`, `ffn_up` (2304 to 9216), `ffn_down` (9216 to 2304), all
Q8_0; `attn_norm`, `ffn_norm`, `ctx_norm` [2304], `attn_q_norm`,
`attn_k_norm`, `attn_k_ctx_norm` [128], `ctx_mix` [4], F32. 92.7 MB of
weights per block.

At the root (10 tensors): `token_embd_norm`, `output_norm`,
`markov_ctx_norm` [2304], `markov_ctx_mix` [4], `mask_embd` [2304 x 7],
`joint_proj` (5120 to 768, BF16, with a bias), `markov_w1` and `markov_w2`
(200058 x 256 each, BF16, 102 MB each) and the bias of `markov_w2`
[200058].

It has no token embedding and no output matrix: it uses the target's.

## What it computes (from llama.cpp's code)

`rms(x) = x / sqrt(mean(x^2) + eps)`, with the drafter's epsilon everywhere.

**From the target, at every position the target processes** (prompt and
verification passes alike): four states of 2304 values, `F_0..F_3`. The
first three are the running residual entering layer visits 5, 23 and 41
(before the layer's own mix, not normed); the fourth is the target's final
normed state. Visits count as here: 48 of them, the core looped three
times.

**Injection, per committed position `p`**, into the drafter's own caches:

```
f_rnn[p] = rms(sum_k markov_ctx_mix[k] * F_k) * markov_ctx_norm
for each block l:
    c   = rms(sum_k ctx_mix_l[k] * F_k) * ctx_norm_l
    K_p = rope(rms_per_head(attn_k_ctx_l . c) * attn_k_ctx_norm_l, position p)
    V_p = attn_v_ctx_l . c
```

The mixes are already softmaxed in the file. K and V are kept in F16.

**A draft of `n` tokens** is a block of `n + 1` rows at positions `pos0` to
`pos0 + n`, `pos0` being the first position not committed yet. Row 0 is the
last committed token, the others are masks:

```
x_0 = rms(target_embedding[last token]) * token_embd_norm
x_i = mask_embd[i - 1]                                  (not normed)
for each block l:
    y = rms(x) * attn_norm_l
    Q = rope(rms_per_head(attn_q_l . y) * attn_q_norm_l)
    K = rope(rms_per_head(attn_k_l . y) * attn_k_norm_l)     (positions pos0 + i)
    V = attn_v_l . y
    the block's K and V join the cache at their positions
    A = softmax(Q . K' / sqrt(128)) V       over the cache
    x = x + attn_output_l . A
    z = rms(x) * ffn_norm_l
    x = x + ffn_down_l . (silu(ffn_gate_l . z) * (ffn_up_l . z))
h    = rms(x) * output_norm
base = target_output_matrix . h             (every row, no softcap)
```

Attention is not causal inside the block: every row sees every row of the
block. Blocks 0 and 2 see the cache from `pos0 - 1024` on, block 1 all of
it. No sink, no relative bias, no clip: plain RoPE attention with the
queries and keys normed per head.

**The head**, one token after the other:

```
prev = last token;  s = 0 (256 values)
for i = 1..n:
    z = joint_proj . [s ; markov_w1[prev] ; h_i ; f_rnn[pos0 - 1]] + bias
    g = sigmoid(z[0:256]);  c = tanh(z[256:512]);  m = tanh(z[512:768])
    s = c + g * (s - c)
    logits_i = 30 * tanh((base_i + markov_w2 . m + markov_w2_bias) / 30)
    prev = argmax(logits_i)
```

`m` is computed from the state before it is updated. There is no
confidence output and no early stop: all `n` tokens are submitted.

**After the target's verification pass**, the drafter needs the target's
four states at every newly committed position (injection) before it can
draft again, the last committed one included.

## Traps the reader listed

- A block of `n + 1` rows is not the first rows of a block of 8: attention
  inside the block is not causal, so the draft depends on its length.
- Context keys are normed with `attn_k_ctx_norm`, block keys with
  `attn_k_norm`; values are never normed. The anchor's embedding is normed,
  the mask rows are not.
- `markov_w2` is `output_matrix . hidden_out` folded in double precision by
  the converter: it is its own tensor, not something to recompute.
- The softcap comes after the bias; `base` is not capped.
- K and V of the block go through the F16 cache like the context's.
- The concatenation order for `joint_proj` is state, `markov_w1[prev]`,
  `h_i`, `f_rnn`.
- The window is 1025 keys, the anchor included.

## What it should cost here (estimate)

From what the kernels of this engine take today (medians, sections 40 to
43 of the notebook), for a draft of 3 tokens (4 block rows):

| part | reads | estimate |
|---|---|---|
| injection of a pass's rows | 15 MB | 0.05 ms |
| three blocks, their products for 4 rows | 278 MB | 0.5 to 0.6 ms |
| their small stages (norms, RoPE, attention over the cache) | | 0.2 to 0.3 ms |
| the target's output matrix on the block's rows | 576 MB | 0.75 ms |
| `markov_w2`, three times one after the other, and three argmax | 3 x 102 MB | 0.4 to 0.5 ms |
| draft | | about 2 ms |

A fifth of a single token, more than a third of it the target's output
matrix. With the passes as they cost today (1.40, 1.77 and 2.20 single
tokens for 2, 3 and 4 rows) and the acceptance llama.cpp measures with
this drafter on this card (notebook, section 39):

| text | best depth | tokens per pass | pass and draft, single tokens | against single steps |
|---|---|---|---|---|
| prose | 1 | 1.57 | 1.40 + 0.15 | 1.01 |
| JSON | 1 | 1.80 | 1.40 + 0.15 | 1.16 |
| code | 2 | 2.62 | 1.77 + 0.18 | 1.34 |

An estimate: nothing on prose, a sixth on structured text, a third on
code. llama.cpp gets more out of the same drafter (1.13, 1.39, 1.58)
because its single token is 17.7 ms: the drafter and a row more are cheap
next to it. What would move these here: the target's output matrix on the
block's rows (a shortlist of candidates is what other engines are said to
use; not in llama.cpp), and the price of a row more in a pass.

## What it needs that the engine does not have

- **The target's four states as registers**, at every row of a pass. The
  final normed state is `result_norm`; the residual entering visits 5, 23
  and 41 has to be copied out where it is.
- **A second weights file** next to the model's, and its tensors in the
  description: the loader takes one GGUF today.
- **Blocks of another family**: RoPE attention with normed queries and
  keys over a cache of its own (one ring of 1025 + rows for blocks 0 and
  2, every position for block 1), a gated feed-forward, the recurrent
  head. The dense products, the norms, the warp sums and the staging are
  the model's.
- **A step that is not a row of the target**: the draft runs once per
  pass, on its own number of rows, after the pass's rows are known to be
  kept or not. How it sits in the description (a second program, or
  blocks behind the target's with their own row count) is the design
  decision to take first.
- **A reference**: llama.cpp names the tensors to dump (`f_rnn`,
  `Kcur_injected-l`, `Vcur_injected-l`, `inp_noise_embd`, `Qcur`, `Kcur`,
  `Vcur`, `l_out-l`, `result_norm`, `result_output`); the head's loop has
  no names and needs a hook (`dspark.cpp:369-400`). `tools/refdump` is
  built against the older checkout.

## Order of work proposed

Each lot ends on a check; the next one starts on a go.

1. **The reference.** `refdump` built against the new checkout as well,
   dumping the target's four states and the drafter's named tensors and
   head for a fixed prompt and depths 1 and 3. Peripheral work, to be
   delegated with its check: the dumps exist, and replaying them through
   llama.cpp's own acceptance gives the counts `tools/spec_accept.py`
   prints.
2. **The target's four states** as registers, checked against the dump.
   Small, and it is the only part that touches the model's blocks.
3. **The design decision**: how a draft sits in the description and in a
   step; the drafter's file in the loader.
4. **Injection**, checked against `f_rnn` and the injected K and V.
5. **The three blocks**, tensor by tensor against the dump, on the CPU
   twin first.
6. **The head**, its logits and its tokens against the dump: the drafts
   must be llama.cpp's tokens on the reference prompt wherever the logits
   are not near a tie.
7. **In the transaction** (notebook, section 38), in place of the stand-in:
   output identical to plain decode, kept tokens per second on the three
   texts of `tools/spec_accept/`.
