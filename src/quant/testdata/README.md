# Decoder fixtures

Bit-exact reference vectors for the quantisation decoders: for each format,
`<format>.raw` holds quantised rows exactly as stored in the GGUF (rows
concatenated) and `<format>.f32` their values decoded by ggml's own
`ggml_get_type_traits(type)->to_float` (little-endian f32, rows concatenated,
one `to_float` call per row). `<format>` is the member name of `quant.Format`.

Produced by `tools/refdump/build/dequant` (`tools/refdump/dequant.cpp`, built by
`tools/refdump/build.sh`) against llama.cpp 690b87d88, from
`~/.local/share/llamacpp-models/inkling-2-mini-UD-IQ4_XS.gguf` (Hugging Face
blob `374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163`).
A row is `shape[0]` elements; for 3-D expert tensors row `r` counts over all
outer dimensions, so row `e * shape[1] + i` is row `i` of expert `e`
(`148608 = 64 * 2304 + 1152`: expert 64, row 1152; `294911`: expert 127, last row).

| fixture | tensor | ggml type | shape | rows | elems/row | raw bytes | f32 bytes |
|---|---|---|---|---|---|---|---|
| `nvfp4` | `blk.0.ffn_gate_up_exps.weight` | nvfp4 | 2304 x 2304 x 128 | 0, 148608, 294911 | 2304 | 3888 | 27648 |
| `q8_0` | `blk.0.attn_k.weight` | q8_0 | 2304 x 1024 | 0, 512, 1023 | 2304 | 7344 | 27648 |
| `q5_0` | `blk.20.ffn_down_exps.weight` | q5_0 | 1152 x 2304 x 128 | 0, 148608, 294911 | 1152 | 2376 | 13824 |
| `q4_k` | `blk.22.ffn_gate_up_exps.weight` | q4_K | 2304 x 2304 x 128 | 0, 148608, 294911 | 2304 | 3888 | 27648 |
| `q5_k` | `blk.20.ffn_gate_up_exps.weight` | q5_K | 2304 x 2304 x 128 | 0, 148608, 294911 | 2304 | 4752 | 27648 |
| `q6_k` | `output.weight` | q6_K | 2304 x 201024 | 0, 100512, 201023 | 2304 | 5670 | 27648 |
| `iq4_nl` | `blk.23.ffn_down_exps.weight` | iq4_nl | 1152 x 2304 x 128 | 0, 148608, 294911 | 1152 | 1944 | 13824 |
| `iq4_xs` | `blk.23.ffn_gate_up_exps.weight` | iq4_xs | 2304 x 2304 x 128 | 0, 148608, 294911 | 2304 | 3672 | 27648 |
| `bf16` | `blk.0.attn_sink_proj.weight` | bf16 | 2304 x 24 | 0, 12, 23 | 2304 | 13824 | 27648 |
| `nvfp4_all` | synthetic (below) | nvfp4 | 4096 | 0 (one row) | 4096 | 2304 | 16384 |

`nvfp4_all`: 64 blocks; block `b` has scale bytes `4b .. 4b+3`, so each of the
256 scale byte values appears once, and in every 16-element sub-block element
`j` carries code `j` (byte `j` of the sub-block is `j | (j + 8) << 4`). Element
1 of sub-block `s` of block `b` is therefore the decoded scale of byte `4b + s`
(ggml's scale includes the 0.5 factor of its doubled E2M1 table). Scale bytes
`0x00`, `0x7f` and `0x80` decode to 0; `0x01` gives 2^-10 (smallest); `0xff`
gives 240 (largest: ggml ignores bit 7, but only `0x7f`, not `0xff`, is mapped
to 0). With a zero scale, codes 9..15 decode to -0.0.

The per-expert NVFP4 tensor scale (`*.exps.scale`) is not part of `to_float`
and is not applied here.

## Commands

From the repository root, after `tools/refdump/build.sh`:

```sh
M=~/.local/share/llamacpp-models/inkling-2-mini-UD-IQ4_XS.gguf
D=tools/refdump/build/dequant
T=src/quant/testdata
$D --model $M --tensor blk.0.ffn_gate_up_exps.weight  --rows 0,148608,294911 --out $T/nvfp4
$D --model $M --tensor blk.0.attn_k.weight            --rows 0,512,1023      --out $T/q8_0
$D --model $M --tensor blk.20.ffn_down_exps.weight    --rows 0,148608,294911 --out $T/q5_0
$D --model $M --tensor blk.22.ffn_gate_up_exps.weight --rows 0,148608,294911 --out $T/q4_k
$D --model $M --tensor blk.20.ffn_gate_up_exps.weight --rows 0,148608,294911 --out $T/q5_k
$D --model $M --tensor output.weight                  --rows 0,100512,201023 --out $T/q6_k
$D --model $M --tensor blk.23.ffn_down_exps.weight    --rows 0,148608,294911 --out $T/iq4_nl
$D --model $M --tensor blk.23.ffn_gate_up_exps.weight --rows 0,148608,294911 --out $T/iq4_xs
$D --model $M --tensor blk.0.attn_sink_proj.weight    --rows 0,12,23         --out $T/bf16
$D --synthetic nvfp4 --out $T/nvfp4_all
```

## Cross-check

Every `.raw` equals the bytes gguf-py's `GGUFReader` reads for those rows, and
every `.f32` equals gguf-py's `gguf.quants.dequantize` of the `.raw` bit for
bit (all nine formats and `nvfp4_all`; gguf-py at the same llama.cpp commit
implements all of them).
