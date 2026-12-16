---
id: 115
title: Research: internal activation & step-0 logit probes (P(</think>), entropy, h_l linear probe, MoE router) for zero-cost thinking=auto
status: CLOSED
priority: low
area: serve
target: research-2026
created: 2026-12-16
---

## Verdict: **NO-GO** (Closed — Not Worth Pursuing)

Every activation / logit probe hypothesis tested on Qwen4-35B-A3B failed to meet our production go criterion (`>= 77%` accuracy & `<= 3%` `high -> off` with reliable OOD generalization) once validated at scale (`N = 1,732`). Keep `tau`'s zero-cost pure-Zig lexical FR+EN router (`tau#11`, `61.6%` acc, `0.02 ms`, `5.1%` `high -> off`) + `neutrino#110` soft `thinking_budget_tokens`.

## Experimental Protocol
- **Hardware & Model**: RTX 3090 (`sm_86`, 24 GiB), `Qwen4-35B-A3B` (`UD-IQ4_XS`, `neutrino-serve` `-Dprofile=voice-1m`, `temperature = 0.0`, `max_tokens = 1`, `cache_policy = "ephemeral"`).
- **Datasets**:
  - **Real `tau` turns (`N = 242`)**: `~/.local/share/tau/sessions/*.jsonl` (`voice = 218`, `coding = 24`; `off = 71` [29.3%], `low = 132` [54.5%], `high = 39` [16.1%]), extracted by `tau/tools/bench_thinking_router.py`.
  - **Large-scale multi-source set (`N = 1,490` public + deconfounded FR/EN)**: `AmirMohseni/reasoning-router-data-v2` (Apache-2.0, 500 rows), `agentlans/prompt-difficulty` (CC-BY-4.0, 540 quantile-bucketed rows), `agentlans/alpaca-prompts-annotated` (360 rows), and 90 length-deconfounded FR/EN/code hard-negatives (`357 off / 553 low / 580 high`). Combined total: **`N = 1,732`** (`428 off / 685 low / 619 high`), reproducible via `tools/bench_hidden_probe.py`.
- **Classifier**: L2-regularized multinomial logistic regression (`3 x 2048` floats = `24 KB`, z-scored per fold) evaluated via strict 5-fold stratified cross-validation, zero-shot OOD transfer (train `N = 1,490` public -> test `N = 242` unseen real `tau`), confidence gating (`P(off) >= tau`), and learning-curve sweep (`N = 200..1,732`).

## Measured Results

### Test 1 — Step-0 Logit Entropy & Immediate `</think>` (`N = 242` real `tau` turns, `38.3 s`, `158.1 ms/turn`)
- `off  (n= 71)`: `entropy mean=0.007, median=0.001, p25=0.000, p75=0.004` | `immediate </think> = 0.0%`
- `low  (n=132)`: `entropy mean=0.021, median=0.002, p25=0.001, p75=0.006` | `immediate </think> = 0.0%`
- `high (n= 39)`: `entropy mean=0.015, median=0.002, p25=0.001, p75=0.008` | `immediate </think> = 0.0%`
- Best entropy-only accuracy: **`31.4%`** (`high -> off = 97.4%`); lexical + entropy hybrid: **`61.6%`** (`+0.0 pp`).
- **Root cause**: after `<think>\n`, Qwen4 almost always emits a deterministic boilerplate opener (`entropy ~ 0.001-0.002 nats`) regardless of difficulty. **Refuted.**

### Test 2a — In-Domain `result_norm` (`f32[2048]`) 5-Fold CV (`N = 242` real `tau` turns, `35.1 s`)
| Probe | Accuracy | Over-think | Under-think | `high -> off` | Recall `off / low / high` |
|---|---:|---:|---:|---:|---|
| `Always Low` baseline | `54.5%` | `29.3%` | `16.1%` | `0.0%` | `0.0 / 100.0 / 0.0%` |
| `Lexical FR+EN` (`tau#11`) | `61.6%` | `25.6%` | `12.8%` | `5.1%` | `39.4 / 81.8 / 33.3%` |
| `result_norm` L2 (`reg=20`) | **`72.7%`** | `14.0%` | `13.2%` | `10.3%` | `67.6 / 78.0 / 64.1%` |
| `result_norm` weighted (`w_high=2, reg=100`) | `70.7%` | `17.8%` | `11.6%` | `5.1%` | — |

### Test 2b — Large-Scale & Zero-Shot OOD Validation (`N = 1,732`, `341.1 s`, `197.0 ms/prompt`)
| Evaluation | Accuracy | Over-think | Under-think | `high -> off` |
|---|---:|---:|---:|---:|
| Public+FR/EN CV (`N=1,490`) — Length-only | `47.1%` | `36.6%` | `16.2%` | `17.2%` |
| Public+FR/EN CV (`N=1,490`) — Lexical FR+EN | `41.3%` | `44.1%` | `14.6%` | `0.2%` |
| Public+FR/EN CV (`N=1,490`) — `result_norm` (`reg=20`) | `55.4%` | `22.4%` | `22.2%` | `7.4%` |
| **Zero-Shot OOD (Train `1,490` -> Test `242` real `tau`)** — Lexical | **`61.6%`** | `25.6%` | `12.8%` | **`5.1%`** |
| **Zero-Shot OOD (Train `1,490` -> Test `242` real `tau`)** — `reg=20, gate=0.00` | **`37.2%`** | `5.0%` | `57.9%` | `74.4%` |
| **Zero-Shot OOD (Train `1,490` -> Test `242` real `tau`)** — `reg=150, gate=0.85` | **`45.0%`** | `20.7%` | `34.3%` | `23.1%` |
| Combined CV (`N=1,732`, `gate=0.00`) — ALL / `REAL_TAU` | `55.9%` / `66.1%` | — | `19.0%` (`tau`) | `6.8%` / `10.3%` |
| Combined CV (`N=1,732`, `gate=0.85`) — ALL / `REAL_TAU` | `53.7%` / `65.7%` | — | `15.3%` (`tau`) | **`1.9%`** / `7.7%` |

- **Learning curve (`reg=50`, 5-fold CV)**: `N=200 -> 53.0%`, `N=400 -> 57.2%`, `N=800 -> 60.0%`, `N=1,200 -> 54.2%`, `N=1,732 -> 51.7%` (no monotonic scaling improvement across heterogeneous sources).

## Why We Closed It (Not Worth Pursuing)
1. **Step-0 logit entropy (`Test 1`) carries zero signal (`31.4%` acc)** due to deterministic `<think>\n` opener tokens.
2. **Final-layer `result_norm` probe does not generalize OOD (`37.2–45.0%` vs `61.6%` lexical)** and even degrades in-domain `tau` accuracy when mixed with public EN datasets (`72.7% -> 66.1%`), due to severe domain/language shift (EN math/QA complexity != FR voice/tool-calling agent need) and final-layer rotation toward next-token lexical projection.
3. **Not worth the added complexity/maintenance** compared to `tau`'s `0.02 ms` pure-Zig lexical router (`tau#11`) + `neutrino#110` soft `thinking_budget_tokens`. (`include_hidden_state` remains cleanly opt-in at zero overhead for future experiments, and `tools/bench_hidden_probe.py` preserves full reproducibility.)

## Relations
- **Related**: `tau#11` (adaptive `thinking=auto` benchmark & lexical baseline — CLOSED), `neutrino#110` (`thinking_budget_tokens` & `first_step_entropy` — CLOSED), `neutrino#99` (LaTER latent reasoning).

## Log

- 2026-12-16 created (OPEN)
- 2026-12-16 OPEN -> CLOSED: NO-GO: Test 1 step-0 entropy refuted (31.4% acc) and Test 2b large-scale N=1,732 result_norm linear probe failed zero-shot OOD transfer to real tau turns (37.2-45.0% vs 61.6% lexical). Keeping tau#11 pure-Zig lexical router.

## Attachments

## Code references

<!-- refs:auto — regenerated by tools/ticket.py; do not edit below -->
<!-- /refs:auto -->
