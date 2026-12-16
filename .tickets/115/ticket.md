---
id: 115
title: Research: internal activation & step-0 logit probes (P(</think>), entropy, h_l linear probe, MoE router) for zero-cost thinking=auto
status: OPEN
priority: low
area: serve
target: research-2026
created: 2026-12-16
---

## Description

Investigate whether internal activations of the already-resident Qwen4-35B-A3B model at the end of prompt prefill (`t = L - 1`, zero extra forward passes, `0 MiB` extra VRAM) can classify turn complexity (`off` / `low` / `high`) for `tau`'s `thinking=auto` router (`tau#11`) better than the `0.02 ms` lexical baseline (`61.6%` accuracy on 242 real turns).

### Hypothesis & Planned Experiments
1. **Test 1 (Zero-training step-0 logit signal — DONE, REFUTED)**:
   - Measure `first_step_entropy` and immediate `</think>` emission right after `<think>\n` across all 242 real interactive `tau` turns.
2. **Test 2 (Residual Stream `h_l` Linear Probe + MoE Router Profile — NEXT)**:
   - Dump the last prefill token's hidden state `h_l` (`f32[2048]` at mid/late layers e.g. `L24`, `L32`, `L39`) and MoE router entropy / top-k expert distribution (`256` experts) across the 242 real turns (+ calibrated FR/EN/code set).
   - Fit an L2 logistic regression probe (`3 x 2048` floats = `24 KB`) in 5-fold cross-validation on CPU.
   - **Go criterion**: beat the `61.6%` lexical baseline by `>= +15 pp` (`>= 77%` accuracy) with `<= 3%` `high -> off` severe misses -> integrate as a `< 1 us` dot product at the end of prefill in `neutrino`.

## Test 1 Measured Results (2026-12-16, RTX 3090, 242 real `tau` turns, 38.3 s)
- `off  (n= 71)`: `entropy mean=0.007, median=0.001, p75=0.004` | `immediate </think> = 0.0%`
- `low  (n=132)`: `entropy mean=0.021, median=0.002, p75=0.006` | `immediate </think> = 0.0%`
- `high (n= 39)`: `entropy mean=0.015, median=0.002, p75=0.008` | `immediate </think> = 0.0%`
- Best entropy-only 2-threshold accuracy: **`31.4%`** (`high -> off = 97.4%`).
- Best lexical+entropy hybrid: **`61.6%`** (`+0.0 pp` over lexical alone).
- **Root cause**: immediately after `<think>\n`, Qwen4 emits a near-deterministic boilerplate opener token (`entropy ~ 0.001-0.002 nats`) regardless of task difficulty. Step-0 logit entropy after `<think>\n` is therefore **refuted** as a difficulty signal; Test 2 (`h_l` residual stream linear probe + MoE router profile before `lm_head` collapse) is the right next experiment.

## Test 2 Measured Results (2026-12-16, RTX 3090, 242 real `tau` turns, 5-fold stratified CV)
- Extracted step-0 `result_norm` (`f32[2048]`, `35.1 s` total, zero kernel/PTX changes) via opt-in `include_hidden_state: true` on `/v1/chat/completions`.
- **Pure `result_norm` L2 linear probe (`reg=20.0`, 5-fold CV)**: **`72.7%` accuracy** (**`+11.1 pp`** over `61.6%` lexical baseline!), `over=14.0%`, `under=13.2%`, `high->off=10.3%`.
  - Recall `off`: **`67.6%`** (`+28.2 pp` vs lexical `39.4%`).
  - Recall `low`: **`78.0%`**.
  - Recall `high`: **`64.1%`** (`+30.8 pp` vs lexical `33.3%`, nearly 2x!).
- **Class-weighted `result_norm` L2 linear probe (`reg=100.0`, `w_high=2.0`, 5-fold CV)**: **`70.7%` accuracy** (`+9.1 pp`), `under=11.6%`, `high->off=5.1%` (matches lexical safety floor at `< 1 us` inference, `24 KB` weights, `0 MiB` VRAM, `0` extra forward passes).
- **Verdict**: Strong **POSITIVE** signal directly inside Qwen4's `result_norm` residual stream before `lm_head` collapse! Next step (Pass 2): expand training set (~1,000+ labeled turns + confidence threshold `P(off) > 0.75` to push `high->off < 2%`), export `24 KB` weights, and run the 3-class dot product natively at end of prefill in `neutrino` (`thinking_effort: "auto"`).

## Test 2b — Large-Scale & OOD Validation (`tools/bench_hidden_probe.py`, `N=1,732`, 2026-12-16)
Dataset: `1,490` public EN + deconfounded FR/EN (`AmirMohseni/reasoning-router-data-v2`, `agentlans/prompt-difficulty`, `agentlans/alpaca-prompts-annotated`, `90` FR/EN hard-negatives) + `242` real `tau` turns (`428 off / 685 low / 619 high`; extracted `1,732 x 2048` `result_norm` vectors in `341.1 s`, `197 ms/prompt`).

1. **5-fold CV on Public + Deconfounded (`N=1,490`)**:
   - Length-only: `47.1%` | Lexical FR+EN: `41.3%` | **`result_norm` probe (`reg=20`)**: **`55.4%`** (`+8.3 pp` vs length, `+14.1 pp` vs lexical -> genuine non-length signal).
   - Confidence gate `P(off) >= 0.85` on combined `N=1,732`: drives `high->off` down to **`1.9%`** (at `53.7%` overall acc).
2. **Zero-Shot OOD Transfer (Train public `N=1,490` -> Test unseen real `tau` `N=242`)**:
   - Lexical FR+EN: **`61.6%`** (`high->off = 5.1%`).
   - `result_norm` OOD probe: **`37.2% - 45.0%`** (`under = 34-58%`, `high->off = 23-74%`).
3. **Combined 5-fold CV (`N=1,732`, evaluated on `REAL_TAU` subset)**:
   - **`66.9%`** (`gate=0.65`) — beats lexical (`61.6%`), but **worse** than the pure in-domain `tau` probe (`72.7%`).
4. **Scientific Conclusions**:
   - **Domain shift kills public-EN -> real-FR-agent transfer**: English math/trivia complexity != French voice/tool-agent thinking need. A production probe MUST be trained on **in-domain `tau` transcripts** (self-collected as the user uses `tau`!), NOT generic English QA datasets.
   - **Layer depth**: `result_norm` (final pre-`lm_head` layer L40) is rotated toward next-token/language projection. Next experiment if revisiting: probe a **mid-layer (`L24`, ~60% depth)** on in-domain `tau` turns once `>= 600` real turns are collected, OR keep the zero-cost `tau` lexical router (`61.6%`, `0.02 ms`, `5.1%` `high->off`) until in-domain logs grow.

## Relations
- **Related**: `tau#11` (adaptive `thinking=auto` benchmark & lexical baseline), `neutrino#110` (`thinking_budget_tokens` & `first_step_entropy`), `neutrino#99` (LaTER latent reasoning).

## Log

- 2026-12-16 created (OPEN)

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
