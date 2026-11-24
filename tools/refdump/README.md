# refdump

Dumps llama.cpp's intermediate tensors and logits for a fixed token list, as
the numerical reference of neutrino's validation harness (roadmap step 2,
`docs/design/architecture.md` §6). A dev tool outside `build.zig`.

## Build

```sh
tools/refdump/build.sh            # LLAMA_CPP=/path/to/llama.cpp overrides the default
```

Uses an existing llama.cpp build: headers from the source tree, `libllama`,
`libllama-common`, `libggml`, `libggml-base` from `build/bin` (rpath set).
Default: `~/dev/thirdparty/cpp/llama.cpp`, build b12611, commit `690b87d88`.
Output: `tools/refdump/build/refdump` and `tools/refdump/build/dequant`.

## dequant

Bit-exact reference for the quantisation decoders (`src/quant/testdata/`, see
its README for the fixture list and commands). Links `libggml-base` only: no
model load, no inference, no GPU. The GGUF header is parsed with
`gguf_init_from_file` (`no_alloc`), the rows are read with `pread`, and each
row is decoded with `ggml_get_type_traits(type)->to_float`.

```
dequant --model F --tensor NAME --rows a,b,c --out PREFIX   # real rows
dequant --synthetic nvfp4 --out PREFIX                       # every NVFP4 scale byte x every code
```

Writes `PREFIX.raw` (the rows' bytes as in the file) and `PREFIX.f32`
(decoded, little-endian f32). A row is `shape[0]` elements; row `r` of a 3-D
tensor counts over all outer dimensions.

## Run

```sh
tools/refdump/run.sh                     # the whole reference set, one job at a time
tools/refdump/run.sh cuda_unfused p1     # one reference, one prompt
python3 tools/refdump/check.py --compare # validate every manifest, compare logits
```

`--nll` (decode mode) also writes `nll.bin`, one F32 per position but the
last: the negative log-likelihood llama.cpp gives the token that comes next,
and prints the perplexity of the prompt. `tools/nll_compare.py` sets it
against the same quantity from neutrino's harness (`-Dref-model-nll=true`).
It is host work inside the timed loop: not for a timing run.


`run.sh` writes to `~/.local/share/neutrino/ref/inkling2_mini_ud_iq4_xs/`
(`OUT` overrides), one directory per reference and prompt, logs and VRAM
traces in `logs/`. Every job runs under `timeout` and a watchdog that kills it
when `nvidia-smi` reports more than 22 GiB in use; before each CUDA job it
unloads any model the llama.cpp router holds and refuses to start without
~16.5 GiB of headroom. The header digest passed to the tool is the SHA-256 of
the GGUF bytes `[0, data_offset)`, checked against the model profile.

| reference | backend | p1 | p2 | p3, p4 | long1 |
|---|---|---|---|---|---|
| `cuda_unfused` | cuda, `GGML_CUDA_DISABLE_FUSION=1` | decode, `named` | decode, `named`, slot subset | decode, `layers` | batch, `none`, last 32 logits |
| `cuda` | cuda | decode, `none` | same | same | batch, `none`, last 32 logits |
| `cuda_batch` | cuda | batch, `none` | same | same | — |
| `cpu` | cpu, no GPU device | decode, `layers` | same | decode, `none` | — |

All logits are kept unless stated. Named taps cost ~23 MiB per token, so p2
keeps slots `0,5,6,11,17,18,23,24,29,35,36,41,47` (first layer, every global
slot, first slot of each loop pass, first slot after the loop);
`P2_SLOTS=- tools/refdump/run.sh cuda_unfused p2` dumps all of them (~190 MB).

Direct use:

```
refdump --model F --tokens FILE --out DIR --backend cuda|cpu --mode decode|batch
        --taps none|layers|named|all [--slots a,b,c] --n-ctx N --logits-last K
        --header-sha256 HEX [--threads N]
```

- `--mode decode`: one token per `llama_process` call, logits computed for
  every token. `--mode batch`: one call per ubatch of 512 tokens (what
  `llama_decode` does internally with a longer batch; it keeps node indices
  relative to one graph), logits computed only for the kept positions.
- `--taps none`: no eval callback. `layers`: `embd`, `l_out-*`, `result_norm`,
  `result_output`. `named`: every node with a real name (not `node_<n>`, not a
  derived `... (view)` name). `all`: every node. `--slots` restricts `named` and
  `all` to these slot suffixes plus unsuffixed names.
- `--logits-last K`: F32 logits of the last K positions (K >= tokens: all).
- `REFDUMP_VERBOSE=1` prints llama.cpp's info log.

## Prompts

`ref/prompts/<id>.txt` and `<id>.tokens` (decimal ids, one per line, from
`llama-tokenize --ids`, vocab-only load, special tokens parsed, no BOS since
`add_bos_token` is false). The ids are the snapshot that counts.

| id | content | tokens |
|---|---|---|
| p1 | English: `The capital of France is Paris, and` | 8 |
| p2 | Python: `def add(a, b):` | 8 |
| p3 | French: `Le chat dort sur le canapé rouge` | 8 |
| p4 | chat special tokens: `<\|message_user\|><\|content_text\|>Hi there!<\|end_message\|><\|message_model\|><\|content_text\|>` | 8 |
| long1 | `AGENTS.md` (2149 tokens), truncated | 2048 |

## Format (version 1)

`manifest.json`: settings, `tokens`, a `logits` descriptor and one entry per
dumped tensor:

```json
{ "seq": 0, "position": 0, "node": 0, "name": "embd", "slot": -1, "op": "GET_ROWS",
  "dtype": "f32", "shape": [2304, 1, 1, 1], "offset": 0, "bytes": 9216 }
```

- `tensors.bin`: raw little-endian data in ggml memory order (`shape[0]`
  innermost; strided views are gathered), each entry at `offset` (64-byte
  aligned, zero padding between entries) for `bytes`.
- `seq`: order of observation over the run. `position`: first token of the
  `llama_process` call that produced it. `node`: index of the node in the order
  the scheduler asks the eval callback, which is the order of the graph after
  backend graph optimisation; it restarts at 0 for every call. `slot`: the
  `-<il>` cache-slot suffix (0..47, not the physical layer), or -1. `op`:
  `ggml_op_desc` (unary and GLU ops by their own name). `dtype`:
  `ggml_type_name` (`f32`, `f16`, `i32`, ...).
- `fusion`: `false` when every node was observed or `GGML_CUDA_DISABLE_FUSION`
  was set, `"partial"` with `named`/`layers` taps (each observed node runs
  alone), `true` for a plain run.
- `logits.bin`: `positions * vocab` F32, position-major, unpadded vocabulary
  (200058), starting at `first_position`.

Same inputs give byte-identical files (no timestamps; timings go to stderr).

## Settings pinned (llama.cpp API)

| setting | value |
|---|---|
| devices | `llama_model_params.devices` = the first GPU only (cuda), an empty list (cpu; `run.sh` also sets `CUDA_VISIBLE_DEVICES=`) |
| layers | `n_gpu_layers = -1` (all 49 on the GPU, `token_embd` stays on the CPU), `split_mode = NONE` |
| loading | `load_mode = MMAP`, `lazy_mode = OFF`, `use_extra_bufts = true` (llama.cpp default) |
| context | `n_ctx = 4096` (checked after creation, nothing auto-fits), `n_batch = n_ubatch = 512`, `n_seq_max = 1`, `kv_unified = false` |
| attention | `flash_attn_type = ENABLED`, `type_k = type_v = F16`, `swa_full = false` (as llama-cli/server/results), `offload_kqv = op_offload = true` on cuda |
| threads | `n_threads = n_threads_batch = 16` |
| warmup | none (the raw API never warms up) |

## What the graph looks like (b12611, Inkling 2 Mini)

- The token-embedding `GET_ROWS` has no name in llama.cpp (`build_inp_embd`
  leaves it `node_<n>`); refdump names it `embd` (it is the `GET_ROWS` whose
  source is `token_embd.weight`). It runs on the CPU. `norm` (slot -1) right
  after it is `rms_norm(embd)` before the `token_embd_norm` weight; the
  weighted product is unnamed.
- `norm-<il>` repeats within a visit (attention input norms, FFN norm); names
  are not unique, `seq` and `node` are.
- In the first layer of each attention-residual block the attention output is
  the FFN input: the same tensor, renamed `ffn_inp-<il>`, so `attn_out-<il>` is
  absent for those slots (40 of 48 present).
- Flash attention runs with the relative-position bias folded into the mask:
  `kq_mask_rel_pos-<il>` = `kq_b + mask`, cast to F16.
- `ffn_moe_gate_up-<il>` is the `MUL_MAT_ID` output only where there is no
  per-expert NVFP4 scale (slots of layers 20-23); elsewhere the named tensor is
  `ffn_moe_gate_up_scaled-<il>`.
- `ffn_moe_topk-<il>` is a view of `ffn_moe_argsort-<il>`.
