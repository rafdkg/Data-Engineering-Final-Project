# Finding Rare Positives at Query-Engine Speed: QSB and QSB-Switch

**Project 6, Direction B (finding positives cheaply) · NYU Data Engineering · Fall 2026**

## Read this first

| | |
| --- | --- |
| **Short paper (8 pages)** | [paper/Project6_short_paper.pdf](paper/Project6_short_paper.pdf) |
| Full report (26 pages, all experiments and proofs) | [paper/Project6_report_A100.pdf](paper/Project6_report_A100.pdf) |
| Slides (21) | [PDF](paper/Project6_slides_A100.pdf) · [PowerPoint](paper/Project6_slides_A100.pptx) |
| Code | [code/](code/) (how to run: [code/README.md](code/README.md)) |
| Raw results | [results/](results/) (one CSV row per run) |

## Question

A semantic filter such as `WHERE AI.IF('the ad sells a real shark product', title)` costs one LLM call
per row. Chung et al. (SIGMOD 2026) label a random sample and train a cheap proxy, which fails when
positives are rare. LTS (SIGMOD 2025) finds rare positives with a cluster bandit, but retrains BERT
every round and runs for hours. **With a fixed budget of LLM labels, can a sampler find more, and more
varied, positives per call than both papers, train a better proxy, and still run at query-engine speed?**

## Answer

- We re-implemented **Chung et al., LTS, AnchorAL and SEALS** and compared them with our
  **Query-Seeded Bandit (QSB)** on the same data: 4 datasets (Toxic Conversations, Jigsaw threat,
  Jigsaw severe, LTS Shark), 9 positive rates (0.3–7.9%), budgets of 500–5,000 labels, 5 seeds.
  Every run was done twice, with gold labels and with **Qwen2.5-14B** labelling every row,
  on NYU Burst A100s.
- **With gold labels QSB beats both papers on positives per call, kinds of positives and gold F1 in
  14 of 18 settings**, and in every setting with at most 1% positives. It finds 9.2× more true
  positives per call than Chung and 3.8× more than LTS, and runs 3.3× faster than LTS.
  With Qwen labels it still wins in 12 of 18.
- **No method tops all three values at once.** We give a bound for each pair and a fit on 885 runs:
  finding more positives per call by narrowing the sample costs kinds and F1.
- The final method, **QSB-Switch**, therefore has three modes and puts F1 first. It has the
  **best gold-label F1 of all 13 methods at every budget** (0.464 at the headline budgets, 0.528 at
  5,000 labels). It was chosen on seed 0 and tested on seeds 1–4.
- **Limitation:** with Qwen labels its labeler check failed, because it judged Qwen on a positive-rich
  set. A prevalence-corrected check fixes this in an offline analysis, which still needs a real run.

### QSB-Switch's three modes

The user's requirement picks the mode; inside the F1 mode, the data decide the final proxy.

| Mode | Use it for | Engine |
| --- | --- | --- |
| **F1 (default)** | a proxy to run over the whole table | QSB seeded by 20 LLM-written positives, 15% random rows; final proxy BERT if the labeler passes a 100-row check **and** (positives are common **or** the budget is at least 2,000), LR otherwise |
| Positives per call | a review queue of found matches | SEALS: each labelled row adds its 100 nearest neighbours as candidates; each batch takes the most likely positives |
| Kinds | exploring a new predicate | QSB seeded by LLM-written positives, LR proxy, 5% random rows (chosen by the design-value sweep) |

### Quality: positives per call, kinds covered, gold F1

Mean of 90 runs per cell (9 settings × budgets 500 and 2,000 × 5 seeds). Positives per call counts
true positives only, so an LLM's false alarms cannot inflate it; F1 is always measured against human
labels. Bold: best in the column.

| Method | Positives per call (gold labels) | Kinds (gold labels) | F1 (gold labels) | Positives per call (Qwen labels) | Kinds (Qwen labels) | F1 (Qwen labels) |
| --- | --- | --- | --- | --- | --- | --- |
| Chung (random + LR) | 0.021 | 0.45 | 0.308 | 0.021 | 0.45 | 0.275 |
| LTS (bandit + BERT) | 0.051 | 0.49 | 0.252 | 0.050 | 0.57 | 0.260 |
| AnchorAL, oracle start | 0.104 | 0.73 | 0.441 | 0.051 | 0.56 | 0.351 |
| QSB (LR) | 0.192 | 0.75 | 0.417 | 0.166 | 0.74 | 0.392 |
| **QSB-Switch, F1 mode** | 0.212 | 0.78 | **0.464** | 0.185 | 0.75 | 0.374 |
| **QSB-Switch, positives mode** (= SEALS) | **0.237** | 0.74 | 0.381 | **0.217** | 0.76 | 0.395 |
| **QSB-Switch, kinds mode** | 0.229 | **0.81** | 0.415 | 0.204 | **0.78** | **0.409** |

- With gold labels each mode wins the value it is for, and no mode wins all three: the trade-off
  that the paper bounds (§6 of the short paper, §10 of the report).
- With Qwen labels the F1 mode is not the best on F1 (0.374). Its labeler check judged Qwen on a
  set with about 20% positives, where Qwen looks precise, and then trusted it on tables with
  0.3–2% positives, where most of its "yes" answers are false. A prevalence-corrected check (0.402
  offline) is the proposed fix; it still needs a real run.
- The kinds mode's numbers come from the design-value sweep (8,460 runs), which re-ran the same
  settings and seeds. Its 15% default point reproduced the earlier runs exactly.

### Speed and LLM tokens

Seconds per query on NYU Burst, mean of the same 90 gold-label runs. "Total" includes embedding the
table once with MiniLM (46 s on average). "Embeddings reused" is the cost of each further query on the
same table.

| Method | Total (s) | Per query, embeddings reused (s) | LLM tokens per true positive found (gold labels) | LLM tokens per true positive found (Qwen labels) |
| --- | --- | --- | --- | --- |
| Chung (random + LR) | 47 | 0.2 | 13,367 | 13,367 |
| LTS (bandit + BERT) | 196 | 196 | 4,959 | 5,157 |
| AnchorAL, oracle start | 50 | 3.2 | 2,641 | 6,273 |
| QSB (LR) | 60 | 13.0 | 1,525 | 1,869 |
| **QSB-Switch, F1 mode** | 99 | 52.5 | 1,420 | 1,681 |
| **QSB-Switch, positives mode** (= SEALS) | 50 | 3.1 | **1,255** | **1,447** |
| **QSB-Switch, kinds mode** | 50 | 3.4 | 1,314 | 1,544 |

- **Tokens per run are the same for every method,** since all buy the same number of labels: 266–289
  Qwen tokens per call, about 133k tokens per run at 500 labels and 532k at 2,000. The F1 mode also
  spends 100 calls (about 28k tokens) once per query on its labeler check, outside the budget.
- **The F1 mode is slower** because it fine-tunes BERT once at the end in 62% of these runs (18 s
  of training and 22 s scoring the table, on average). It is still about 2× faster than LTS, which
  runs BERT inside its loop.
- The kinds mode's times are those of the same sampler at its 15% default; the sweep measured the
  same 1.3 s sampling loop at 5% random.
- Labelling every row with Qwen instead would take 0.0127 s per row on one A100, about 34 minutes for
  Jigsaw's 159,571 rows. The positives and kinds modes ran on CPU nodes, the others on A100 nodes, so
  their sampling-loop times (1–3 s against 10–11 s) are not directly comparable.

## Repository layout

```text
paper/          short paper, full report, slides (PDF + PPTX); paper/source/ has the Markdown and build scripts
code/           everything that produced the numbers (see code/README.md)
  repro/          all methods, the experiment runner, summaries, rule selection, design-value sweep
  hpc/            NYU Burst Slurm jobs (A100 for embeddings, BERT and Qwen; CPU for LR-only methods)
  tri/            shared metrics (kinds coverage)
  Data-Engineering-Final-Project-core/   the QSB library (nhs) at commit 21eaf82, data preparation
results/        per-run CSVs of every experiment (all_hpc.csv = all runs), summaries, sweep curves
earlier_work/   this repository before the final study: the first QSB benchmark (20 Newsgroups,
                Toxic, Jigsaw, Shark; random, Top-K, keyword, SEALS and LTS-LR baselines,
                ablations), kept with its history
```

Datasets are not redistributed (Jigsaw's Kaggle licence); [code/README.md](code/README.md) explains how
to download them. No API keys or personal paths are stored in this repository.
