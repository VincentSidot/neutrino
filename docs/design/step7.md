# Step 7: what to decide before writing it

> **Archived design brief (2026-11-24, Inkling 2 Mini).** Step 7 is complete; see
> [docs/STATE.md](../STATE.md) and [qwen4-notebook.md](qwen4-notebook.md) for current state.

Roadmap step 7 is prefill, speculative decoding and an OpenAI-compatible
server. This page is the brief for it: what is known, what the owner has to
decide, the order of work proposed and the first measurement to make. Nothing
of it is implemented. Written 2026-11-24.

Sources: `docs/STATE.md`; the notebook (`architecture.md`), sections 30 to
33; the readings of Strata, Basalt and llamAmpere (section 32, by reader
agents, not checked line by line); and the Nov 2026 external reviews.

## What the step is for, and how it is measured

Single-token decode is at about 98 tok/s and 46 % of its bandwidth ceiling.
Every other engine gets its large numbers from the model's drafter: a few
tokens are guessed, the model checks them in one pass, and the pass costs
less than as many single tokens. That is the multiplier; decode work only
matters from here on if it makes that pass cheaper.

The metric is **committed tokens per second**: tokens kept divided by wall
time, drafting and rejected work included, reported with the context length,
the kind of text (the acceptance rate depends on it: other engines report
1.7 tokens per draft on prose and 5.6 on structured output) and the sampling
settings. Prefill is reported apart, in prompt tokens per second.

## What is known

**This engine today**

- A step processes one token row: `limits.max_rows = 1`
  (`src/models/inkling2_mini.zig:41`). Phases, registers and kernels take a
  row index everywhere (`b.reg(name, token)`, `items(rows)`), and a token's
  K and V are written to the cache before the scores read them back, so
  several rows per step is what the design was written for. It has never
  been run on this model.
- The window cache is a ring of `window + 1` cells. A row written at
  position `p + j` lands on the cell of position `p + j - 1025`, which the
  row at `p` still reads for `j >= 2`: with several rows the ring needs
  `window + max_rows` cells. The short convolutions keep 4 lags the same way.
- One CUDA graph per plan level, captured for the row count of the first
  use; launch sizes are computed in `u32` without a check.
- No drafter weights on this machine, and none in the GGUF (744 tensors, all
  consumed by the model). No tokenizer in the repository: prompts are token
  files.
- The grid barrier has no proof and no stress test (`docs/STATE.md`, known
  holes). More rows per step means more data crossing it.

**What a pass over several rows would read** (measured 2026-11-24 on the
reference dumps, p1 to p4, 48 layer visits, windows of consecutive tokens;
short prompts, 61 to 427 windows per line):

| rows | distinct experts routed to, mean | against one row |
|---|---|---|
| 1 | 8.0 | 1.00 |
| 2 | 12.4 | 1.55 |
| 4 | 18.6 | 2.32 |
| 5 | 21.1 | 2.64 |
| 8 | 30.0 | 3.75 |

Consecutive tokens share experts far more than chance would give (29 for 4
rows if routing were independent). The expert products are a quarter of a
token's time: if a pass reads each expert once for all the rows that route
to it, 4 rows cost 2.3 times one row there, not 4. The dense projections and
the head read the same weights whatever the row count. So a pass over 4 rows
should cost well under 4 single tokens; llama.cpp measures 1.6 times one for
4, Strata models about 2 for 4 and 2.7 for 8 with independent routing. What
it costs here is not known and is the first thing to measure.

**What the other engines do** (section 32)

- All three verify drafted tokens with the kernels of decode run on several
  rows, each row reading the rows before it in the same pass.
- State under speculation: Strata writes to staging buffers and commits the
  accepted path with two kernels. Basalt writes in place at the position
  modulo the ring and lets the next pass overwrite rejected rows: no
  rollback, rings sized for the window plus the rows.
- Acceptance: Strata at temperature 0 only, exact match. Basalt under
  sampling too and exactly: each position draws from a generator keyed on
  the seed and the position, and a draft is kept when the model's own draw
  is that token. llamAmpere's default rule is not exact (0.009 KL per token
  by its author's measure).
- The drafter is the model's own block drafter (three block-attention layers
  fed by the target's state at four visits, a small recurrent head over a
  shortlist of candidates). llamAmpere found a fixed depth of 4 fastest on
  this card; Basalt picks the depth from the drafter's confidence and the
  measured cost of each depth.
- Prefill: Strata and Basalt use other kernels (cuBLAS, tensor cores) on
  hundreds of rows and do not keep the bits of decode.

## Decisions for the owner

Taken on 2026-11-25: 2, yes, exact. 3, in place and overwritten, to be
proved by the test; staging if it fails. 4, the same pass now; a faster
path may be tried if prompt speed asks for it. 5, the model's own drafter
(below), a stand-in until its lot. 6, exact only: the fastest lossless
engine first, what precision buys comes after. 7, eight rows at most,
memory measured at 2, 4 and 8. The barrier's stress test before lot A:
done (notebook, section 35). A single chain of drafts for now; a tree of
candidates (several choices where the drafter hesitates, each row reading
its own branch only, a state per branch) is a shape to try later, once a
row's cost and the acceptance by position are measured.

The drafter, by a reader agent on 2026-11-25 (not checked here): its
weights are public, `mtp.safetensors` in the vendor's repository, 636 MB in
BF16, 318 M parameters; three layers and a small recurrent head, fed by the
target's state at four visits, 7 tokens a block. Every engine read uses it
and nothing else; llamAmpere drafts 4 deep on a 3090, llama.cpp found 5
fastest, Basalt picks the depth from the confidence. llama.cpp merged its
support on 2026-11-24 (PR #32218): the reference to validate against, once
the local build is updated.

1. **Closing step 6.** Decided 2026-11-25: step 6 is closed, on the
   criterion of the second review: decode work continues only where it
   makes the verification pass cheaper. The two items it carried over were done on
   a card at rest on 2026-11-25 (notebook, section 34): the three attention
   changes of 2026-11-24 are confirmed, the occupancy trial gives nothing.
2. **Exactness of verification.** Proposed: a pass over M rows gives, row by
   row, the bits M single steps give. It is what makes greedy speculation
   invisible in the output, it is what the fingerprints can check, and the
   kernels are built for it (a row's lanes and sums do not depend on the
   other rows).
3. **State under speculation.** Proposed: write in place and overwrite
   (Basalt's way), with rings of `window + max_rows` cells and convolution
   rings of `lags + max_rows`. It fits what the kernels already do (the
   cache is written first and read back) and needs no commit kernel. To be
   settled by a test, not by argument: zero, partial and full acceptance
   across the ring's wrap, against single steps.
4. **Exactness of prefill.** Either prefill is the same pass with every row
   accepted (exact, limited to the rows a pass can take, slow by the other
   engines' standards), or a second path on tensor cores validated by KL.
   Proposed: the first now, since it comes with decision 2 for nothing; the
   second only if prompt speed becomes the bottleneck of a real use.
5. **The drafter.** Its weights have to be obtained (the vendor's
   checkpoint, or a converted file) and its blocks written and validated
   against a reference like the model's were. Until then, the transaction
   can be built and measured with a stand-in: the prompt's own next tokens
   as "drafts" (every draft right: the ceiling), or shifted ones (every
   draft wrong: the cost of rejection).
6. **Acceptance.** Proposed: exact match at temperature 0 first; then the
   position-keyed draw, which stays exact under sampling and needs the
   sampler to see each row's logits. Not llamAmpere's rule.
7. **Rows per pass and memory.** Proposed: 8 at most, as the drafter's block
   is 8. Registers, staging and one graph per row count come on top of the
   18.9 GiB of today, plus the drafter; the budget is 22 GiB peak.

## Order of work proposed

Each lot ends on a check or a number, and the next one is only started on a
go.

- **A. A pass over several rows, exact.** `max_rows` raised, rings sized,
  graphs keyed by the row count, checked launch sizes. Check: for 2, 4 and 8
  rows, logits of every row and final state bit-identical to single steps,
  on p1, on long1 across the window's wrap, and at the context edges; the
  CPU twin the same. Number: milliseconds for a pass of 1, 2, 4, 8 rows.
  This number decides everything after it.
- **B. The expert products for several rows**, if A shows they dominate: one
  kernel that reads an expert once for all the rows routed to it.
- **C. Prefill by passes**, which is A with every row kept. Number: prompt
  tokens per second.
- **D. The transaction with a stand-in drafter**: positions advance by the
  accepted count, rejected rows are overwritten. Check: output identical to
  plain decode whatever the drafts; committed tokens per second at 100 % and
  at 0 % acceptance.
- **E. The drafter**: weights, blocks, validation, its cost per draft.
- **F. Acceptance under sampling**, depth of the draft.
- **G. Tokenizer and server**: peripheral work, to be delegated with a
  pass/fail check (token ids identical to llama.cpp's on a corpus; the
  server answering the requests of a reference client).

Before A: the barrier's stress test, which the reviews designed and which
costs less than a wrong result found later. Done on 2026-11-25.

## The first measurement

Lot A in its smallest form: `max_rows = 4` with rings of `window + 4`, one
step of four rows against four steps of one row at a context under the
window, logits and state compared, both timed. If the bits differ, the
places where the design assumed one row are found now; if the pass costs
close to four single tokens, speculation is not worth building on these
kernels as they are and lot B comes first.
