# TRIAD vs. the two papers' samplers, on the QSB datasets (2026-11-27)

Question: is there a sampler that beats Chung et al. (random sample + class-weighted LR) and LTS
(cluster Thompson sampling with F1 reward) on (1) positives per LLM call, (2) distinct kinds of
positives, (3) proxy F1 on gold labels, and if not one, three specialists?

## Protocol (identical to QSB, pinned commit 21eaf82)
- Datasets/tasks: 20NG comp (dev/control), Toxic Conversations, Jigsaw threat, Jigsaw severe union,
  LTS Shark. Same prepare/embed code, MiniLM-L6-v2, same pos-rate subsets, 30% holdout (Shark: 499
  expert ads), budgets 500 (+2000 Shark), batch 25, replayed labels (gold; Shark = shipped labels).
- Every run goes through the original `nhs.run.run_one`; final proxy = class-weighted LR, thr 0.5.
- Chung = `random`. LTS = best of `lts_lr` and `lts_lr_b0` (f1_baseline 0) per metric, i.e. favourable to LTS.
- Kinds = gold subtypes where they exist + label-free coverage of 20 k-means clusters of the pool's
  positives (fit once per task/rate/seed, independent of any sampler).
- Tuning: two sweeps on 20NG only, seeds 100-102 (`results/dev*`). Evaluation: seeds 0-4
  (`results/final`, `final_b`) and fresh confirmation seeds 5-9 (`results/confirm`).
- `triad_b` (balance cap) was added after seeing seeds 0-4; it is only fairly tested on seeds 5-9.

## TRIAD
Per batch after 10% query seeds: exploit (LR prob + kNN-of-positives bonus, de-duplicated),
explore (farthest-first among predicted positives), boundary (|p-0.5| smallest), random.
Presets in `samplers_tri.py`. ~20 ms/round (QSB 16, SEALS 27).

## Results (16 settings; mean over 5 seeds; "beats both" = above Chung AND LTS)
| method | seeds | ppc | kinds | F1 | beats both on all 3 |
|---|---|---|---|---|---|
| Chung (random) | 0-4 / 5-9 | .020 / .021 | .359 / .362 | .336 / .331 | — |
| LTS (best stand-in) | 0-4 / 5-9 | .051 / .050 | .429 / .431 | .348 / .357 | — |
| SEALS | 0-4 / 5-9 | .256 / .251 | .709 / .689 | .427 / .420 | 11 / 11 |
| **QSB** | 0-4 / 5-9 | .212 / .215 | .713 / .705 | **.457 / .450** | **13 / 13** |
| TRIAD | 0-4 / 5-9 | .237 / .235 | .714 / .688 | .434 / .423 | 11 / 11 |
| TRIAD-B | 0-4 / 5-9 | .203 / .199 | .709 / .681 | .441 / .429 | 11 / 11 |
| TRIAD-Yield | 0-4 / 5-9 | .252 / .245 | .697 / .652 | .420 / .412 | — |
| TRIAD-Kinds | 0-4 / 5-9 | .236 / .226 | .725 / .690 | .424 / .430 | — |

Paired sign tests (80 setting-seed pairs): QSB > Chung and > LTS on all three metrics, p <= 3e-4,
on both seed sets. TRIAD > both on ppc and kinds (p < 1e-10); on F1 p = 1e-3 (seeds 0-4) but
p = 0.125 vs LTS on seeds 5-9. TRIAD vs QSB: +0.02 ppc (p < 1e-6), kinds tie, F1 -0.02 (n.s.).

Settings no method wins on F1 over Chung/LTS: Toxic 0.1% (all F1 = 0), and common-positive
settings (Toxic natural 7.9%, Shark natural 5.5% @500) where random-like samples give better
calibrated LR. TRIAD/SEALS cold-start failure: Jigsaw-severe 0.5%, seeds 6-9 -> 0-1 positives
(query seeds miss; no exploration until a positive exists). QSB's cluster bandit avoids this.

## Not comparable / not claimed
- LTS paper's own system (BERT + GPT-4) reports Shark F1 ~.87 at 2000 labels; best here ~.82 with
  an LR proxy and shipped labels. We beat LTS's *sampling method* under a fixed LR proxy, not the paper's system.
- Chung et al. report no needle-regime results; "Chung" here is their default sampler + proxy.
- No live LLM calls; budgets are simulated label counts.
