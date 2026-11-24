# State of the engine

The page to read first. `docs/design/architecture.md` is the notebook: every
experiment in order, with its numbers. This page is what is true now, and it
is rewritten, not appended to. Last update: 2026-11-24.

## Where the project is

Roadmap step 6 (fusion), on Inkling 2 Mini (UD-IQ4_XS) and one RTX 3090.
Steps 1 to 5 are closed. `main` was fast-forwarded to `step6/fusion` on
2026-11-24 (at `496e777`); the branch has moved on since.

## Speed

Decode of long1, 1100 tokens, logits read back at every token, card at rest
(47 to 65 °C, SM clock 1921 to 1964 MHz): **10.36 to 10.48 ms per token,
about 96 tok/s**. That is the mean over a context that grows from 0 to
1100 tokens, not the speed at 1100.

Against llama.cpp, runs in turn on the same tokens, with a desktop at work
on the card (both engines about 9 % slower than at rest): 2048 tokens, 84.6
to 85.2 tok/s against 53.8 to 53.9, a ratio of 1.58; 256 tokens, 85.6 to
90.6 against 52.9, about 1.65. Not measured at rest since the changes of
2026-11-24.

Where a token goes (`tools/budget.py` on a trace of the last 32 tokens;
bytes are those of the device layout):

| post | launches | ms | MB read | floor ms | of the bandwidth | above the floor |
|---|---|---|---|---|---|---|
| experts (two products) | 96 | 2.75 | 1874 | 2.00 | 73 % | 0.75 |
| projections of attention | 96 | 2.07 | 1385 | 1.48 | 71 % | 0.59 |
| scores and values | 96 | 1.07 | 201 (estimate) | 0.22 | 20 % | 0.86 |
| head | 1 | 0.67 | 576 | 0.62 | 92 % | 0.05 |
| levels (everything small) | 511 | 4.16 | 303 | 0.32 | 8 % | 3.83 |
| token | 800 | 10.72 | 4339 | 4.64 | 43 % | 6.09 |

The floor is bytes read divided by 936 GB/s: 216 tok/s. The engine is at
43 % of it.

## Correctness

`tools/check.py` runs the checks below except the perplexity (a recorded
experiment, `-Dref-model-nll=true`) and compares what the harness prints
with `tests/fingerprints.json`.

- Unit tests of every kernel family; lint.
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
- `tools/check.py mutate` breaks the code in four places and wants the
  checks to fail.

## How to work on it

`AGENTS.md` lists the commands. In short: `tools/bench.py build` then
`bench.py ab` to compare two versions (never two first runs), `bench.py
trace` and `tools/budget.py` for where the time is, `-Dclock=true` and
`tools/clock_table.py` for the time of a stage inside its kernel,
`tools/kernels.py` for registers, occupancy and machine code against its
source. A full rebuild and run is 72 s.

The instruments check each other: on a `-Dclock=true` binary, `bench.py
trace` fits the trace's kernel durations to the clock's cycles (the twelve
sequences fall on one line within 0.25 µs; the clock rate that fits is 2 %
under the one `nvidia-smi` reports, not explained). `bench.py` says when the
card is not at rest (a desktop at work on it cost 13 % on a decode): such
times are not comparable with the others.

Before optimising something: its line in the budget table, an estimate, and
the cheapest measurement that could refute the estimate, made first.

## Leads, with what is known

- **Occupancy of the dense products.** 16 of the 27 `attn_dense` kernels,
  4 of the 27 `ffn_moe_gate_up_scaled` and `attn_proj` take 48 registers and
  hold two CTAs per SM instead of three. The expert products ran 4 µs faster
  with three (section 25). Not tried on these.
- **Scores and values**: 20 % of the bandwidth, 0.86 ms above their floor
  in the table above. Since then the scores read a key once for its three
  query heads: 15.7 to 9.9 µs per launch, about 0.28 ms per token, measured
  with a desktop at work on the card and not yet at rest (section 33). The
  two stages behind (the weights of the window, the sum of the values) now
  request their keys together instead of one at a time: 2.8 and 2.6 µs
  less per launch, about 0.24 ms per token, same conditions. The budget
  table above predates these three changes.
- **What a stage costs.** The barrier's fence empties the SM's first-level
  cache on every thread at every barrier; every stage may be starting
  cold. A hypothesis with a short test (section 33).
- **Levels**: 3.83 ms above the floor in 511 launches. A stage costs the
  trips to memory its threads make one after the other (section 27);
  merging stages only removes a barrier, 0.4 to 0.9 µs each (section 28).
  The heaviest single line is the ranking of the experts.
- **A product that starts during the levels before it**: 3 µs per pair once
  its loads are throttled, perhaps 0.4 to 0.5 ms per token on three pairs
  (section 30). Experimental code in a `git stash`.

## Decisions waiting for the owner

- The megakernel: the overlap it was hoped to buy measured small (section
  30). Not recommended as the next step.
- An exit criterion for step 6. It has none, so its optimisation has no
  natural end.

## Known holes

- The grid barrier rests on an argument, not on a proof: every thread
  fences its writes (`membar.gl`) before arriving, a CTA's first thread
  counts arrivals with an atomic and polls with volatile loads, and the
  stage behind reads with ordinary loads. No documented release/acquire
  pattern, no stress test of data exchanged between CTAs across a barrier.
  The reviews of 2026-11-24 (`docs/reviews/`) give a protocol in PTX's
  documented terms and a design for the stress test; neither is done.
- On the whole model the tensor-by-tensor comparison with the reference is
  reported, not enforced, and a tap missing from the dump is skipped.

- The CPU twin and the KL cover p1 (8 positions) only; perplexity one
  prompt of 2048 tokens.
- `tools/budget.py` is written for this model and estimates what the KV
  cache reads from the context length.
- One variant of the section 30 experiment computes different results from
  run to run. The second review found why in its code (CTAs that never
  initialise a flag they then read); not yet confirmed by a run. It is not
  in the tree.
- Lines annotated by `tools/kernels.py lines` come from a build that orders
  the instructions of one kernel in nine differently from the embedded one.
