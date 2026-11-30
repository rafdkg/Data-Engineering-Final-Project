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

| Method (gold labels, mean of 90 runs, budgets 500 + 2,000) | Positives per call | Kinds covered | Gold F1 |
| --- | --- | --- | --- |
| Chung (random + LR) | 0.021 | 0.45 | 0.31 |
| LTS (bandit + BERT) | 0.051 | 0.49 | 0.25 |
| AnchorAL, oracle start | 0.104 | 0.73 | 0.44 |
| SEALS (LR) | **0.237** | 0.74 | 0.38 |
| QSB (LR) | 0.192 | 0.75 | 0.42 |
| **QSB-Switch (F1 mode)** | 0.212 | **0.78** | **0.46** |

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
