---
title: "Finding Rare Positives Fast: Reproducing Chung et al., LTS, AnchorAL and SEALS, and Evaluating QSB and QSB-Switch"
subtitle: "Project 6, Direction B · NYU Data Engineering · 29 November 2026"
---

## Abstract

Yes: QSB beats both papers on positives found per LLM call, distinct kinds of positives and gold F1 in 14 of 18 settings, and runs 3.3× faster than LTS. We re-implemented Chung et al. (SIGMOD 2026), LTS (SIGMOD 2025), AnchorAL (NAACL 2024) and SEALS (AAAI 2022) and ran them with QSB on four datasets (Toxic Conversations, Jigsaw threat, Jigsaw severe, LTS Shark), nine positive rates, budgets of 500 and 2,000 labels and five seeds, then repeated everything at 1,000 and 5,000 labels. Every method was run twice: with gold labels, and with Qwen2.5-14B labelling every row on an A100.

With gold labels, QSB finds 9.2× more true positives per call than Chung and 3.8× more than LTS, covers 0.26–0.30 more of the positive kinds, and raises gold F1 by 0.11–0.17. It needs 60 s per query against LTS's 196 s, or 13 s once the table's embeddings exist, and 3.3–8.8× fewer LLM tokens per true positive. Its only losses are the two settings where positives are common (Toxic 7.9%, Shark 5.5%), where QSB-Auto recovers the F1. With Qwen's noisier labels QSB still wins in 12 of 18 settings. Against AnchorAL, QSB finds more positives and kinds under both label sources; F1 ties with gold labels and favours QSB with Qwen labels. Combining the two (QSB-Anchor) adds only a non-significant F1 gain with clean labels and loses positives with Qwen labels.

QSB is not the best sampler on every value. SEALS, a simpler nearest-neighbour baseline, finds more true positives per call (0.237 vs 0.192 with gold labels); QSB has the higher gold F1 (56–30 paired runs), and with Qwen labels the F1 ties. Keyword rules written by Qwen find few positives, partly because Qwen censored 8 of its 135 keywords with asterisks. Its synthetic positives, used as extra seeds, give QSB 0.02 more true positives per call, although 5 of the 20 Shark examples break the task's own exclusions. With more labels the gap to the papers narrows but holds: QSB is above both papers on all three values in 6 of 9 settings even at 5,000 labels, where LTS's F1 comes within 0.03 of QSB's.

No single method tops all three values. We show why, with a bound for each pair of values and a fit on our runs: finding more positives per call by narrowing the sample costs coverage of rare kinds and the proxy's F1. The final method, QSB-Switch, therefore has three modes and puts F1 first: QSB seeded by LLM-written examples, plus a BERT proxy when positives are common or the budget is large and the labeler is trustworthy. It was chosen on one seed and has the best gold-label F1 of all 13 methods at every budget: 0.464 at the headline budgets, and 0.528 at 5,000 labels, a budget never used to choose it. With Qwen labels its labeler audit failed because it judged Qwen on a positive-rich set; a prevalence-corrected audit fixes this in an offline analysis, which still needs a real run. A sweep of 47 values of QSB's own design settings (8,460 runs) shows that its defaults sit where F1 is flat, and that the share of random rows alone moves positives, kinds and F1 against each other.

## 1. Problem and the papers

A semantic filter such as `WHERE AI.IF('the ad sells a real shark product', title)` costs one LLM call per row. The standard shortcut is a proxy: label a small sample with the LLM, train a cheap classifier, and run it on the rest. It works when positives are common and breaks when they are needles (0.1–5% of rows), because a random sample then holds only a handful of positives.

**Chung et al., SIGMOD 2026** ([arXiv 2603.15970](https://arxiv.org/abs/2603.15970)) is the fast side.

- Random sample of 200–1,000 rows, labeled by Gemini 2.5 Flash; Gecko embeddings (768-d); sklearn logistic regression with `class_weight='balanced'`.
- Falls back to the LLM when the proxy's accuracy on its own training sample is more than 0.1 below the LLM's.
- Benchmarks are mildly imbalanced (at most about 12:1). On rare-positive sets the authors call training "near impossible" (§5.3), and their stratified active-learning sampler is 51,639× slower than random (Table 10).

**Barbosa et al., LTS, SIGMOD 2025** ([arXiv 2504.21211](https://arxiv.org/abs/2504.21211), [code](https://github.com/VIDA-NYU/LTS)) is the rare-positive side.

- LDA topic clusters; a Thompson-sampling bandit picks one cluster per iteration; inside it, up to half the rows are ones the current model predicts positive.
- GPT-4 labels the rows; bert-base-uncased is fine-tuned every iteration; reward = the new model beats the best F1 so far on about 500 expert-labeled ads.
- 10 iterations × 200 rows = 2,000 labels; F1 0.82–0.94; 0.77–4.81 hours per task.

**Lesci and Vlachos, AnchorAL, NAACL 2024** ([ACL Anthology](https://aclanthology.org/2024.naacl-long.467/)) is a third, active-learning baseline added on request.

- Each round, labelled rows of each class act as anchors; their nearest unlabelled neighbours form a small subpool, and the rows the model is least sure about are labelled.
- Built for large, imbalanced pools: it scores only the subpool, so the model never runs over the whole table during the loop.

**Coleman et al., SEALS, AAAI 2022** is the handout's Direction B baseline: it restricts the candidates to the nearest neighbours of labelled rows and labels the ones the model rates most likely positive. The handout also asks whether an LLM can help find positives directly, so we tested two LLM-written assets: keyword rules and synthetic positive examples.

**The question (Direction B).** Is there a sampler that beats both papers on positives found per LLM call, distinct kinds of positives found, and final F1 on gold labels, while keeping query-engine speed?

**Hypothesis.** When positives are rare (at most a few percent of rows), a cluster bandit that starts from the query, rewards every positive it finds and keeps a millisecond LR proxy in its loop finds more and more varied positives per LLM call than random sampling (Chung) or an F1-rewarded BERT bandit (LTS), and trains a better proxy, in seconds rather than minutes.

## 2. Reproduction setup

All four papers were re-implemented from their text and released code and run with QSB on the QSB benchmark's datasets, splits and budgets, on NYU's Burst cluster: A100 40 GB GPUs for embeddings, BERT and the LLM labeler, CPU nodes for the methods that use only the LR proxy (AnchorAL, SEALS, the keyword and synthetic-seed baselines, QSB-Anchor).

| Dataset | Rows | Positive = | Settings (positive rate) |
| --- | --- | --- | --- |
| Toxic Conversations (MTEB) | 99,583 | human toxicity label | natural 7.9%, 1%, 0.5% |
| Jigsaw threat | 159,571 | threat | natural 0.30% |
| Jigsaw severe | 159,571 | threat, identity hate or severe toxic | natural 1.9%, 0.5% |
| LTS Shark (eBay titles) | 14,990 | real shark, ray or chimaera product | natural 5.5%, 1%, 0.5% |

- **Budgets:** 500 and 2,000 LLM labels per run for the headline results, the papers' own operating points (Chung uses 200–1,000 labels, LTS 2,000). A budget curve adds 1,000 and 5,000 (§8). **Test set:** QSB's stratified 30% holdout (Shark: the 499 expert-labelled ads).
- **Runs:** 9 settings × 2 budgets × 5 seeds = 90 paired runs per method and label source at the headline budgets, and 90 more for the budget curve: 4,320 runs over 12 methods, plus 720 runs of QSB-Switch.
- **Two label sources.** Gold labels, and Qwen2.5-14B-Instruct answering every row once (vLLM 0.8.5, bf16, temperature 0, the same few-shot yes/no prompts as the Gemini calibration, texts cut at 2,000 characters). Every method buys from the same answers.
- **What "gold" means on Shark.** On Toxic Conversations and Jigsaw every row has a human label. On Shark only the 499 expert-labelled test ads do. The 14,491 pool ads carry the `label` column shipped with LTS's `shark_trophy.csv`, the file LTS's own code reads as its labelling source; these labels are not expert labels. Shark's "gold" runs buy those shipped labels, and Shark's positives per call and kinds are counted against them. Shark's F1 is always measured on the 499 expert ads.
- **Chung (faithful):** random sample of the whole budget → embeddings → LR with balanced class weights, threshold 0.5. The fallback rule is evaluated and reported.
- **LTS (faithful to the released code):** LDA topics (5 for Shark, 10 otherwise); Beta(0.5, 0.5) prior; decay 0.99; one cluster per iteration; 10 iterations of 50 or 200 rows; a cluster with no predicted positives is redrawn. bert-base-uncased, continued fine-tuning each iteration (lr 2e-5, batch 32, up to 20 epochs, early stop patience 5, class weights [0.2, 0.8], max length 512). Reward = weighted F1 on the expert set beats the best so far (starting at 0.5).
- **LTS's expert validation set:** 500 pool rows with up to 20% positives, like the paper's Shark expert set (102 of 499). It is free for LTS, is not counted in its budget, and is removed from every method's pool.
- **Metrics.** Positives per call = true positives among the rows a method bought / LLM calls, counted with the gold labels, not the labeler's answers, so an LLM's false alarms cannot inflate it; the LLM-said rate is reported beside it. Kinds = share of 20 k-means clusters of the pool's gold positives that the labelled rows hit. F1 = positive-class F1 of the final proxy on the test set, which has human labels on every dataset. Wall-clock time per stage, and exact Qwen token counts for the rows each method bought.

**Deviations, all applied equally or in the baselines' favour.**

- Qwen2.5-14B replaces Gemini 2.5 Flash (Chung) and GPT-4 (LTS). A free-tier Gemini key allowed 476 real calls, used to measure tokens and latency.
- MiniLM-L6 replaces Gecko (Chung) and MPNet (AnchorAL) for every embedding method.
- AnchorAL and SEALS use the benchmark's LR proxy instead of their papers' BERT or ResNet models, so the comparison is between samplers.
- LDA uses scikit-learn (one online pass, like gensim's defaults), seeded.
- BERT uses dynamic padding and fp16: the same model as LTS's code, but faster, which favours LTS on speed.

**Reproduction check against the published numbers.** Both papers report a headline number on a dataset we share.

| Check | Paper | This reproduction |
| --- | --- | --- |
| Chung et al., Toxic Conversations (Table 5; 11.61:1 class ratio, i.e. ~7.9% positives, as here) | LLM macro F1 0.648; proxy 0.653; proxy / LLM 1.006 | LLM (Qwen) macro F1 0.630 vs human labels; Chung proxy on Qwen labels 0.552 (500 labels) and 0.546 (2,000); proxy / LLM 0.87 |
| LTS, Shark at 2,000 labels | F1 0.87 against the expert labels | 0.79 (gold labels, 5 seeds) |

The labeler side reproduces: Qwen's macro F1 on Toxic Conversations is within 0.02 of the paper's Gemini. Both proxies come out lower than published. For Chung the gap is 0.10 macro F1, and the likeliest cause is the embedding: MiniLM-L6 (384 dimensions) replaces Gecko (768). For LTS the gap is 0.08 F1, with Qwen and gold labels in place of GPT-4 and the paper's exact expert sets. Every method here uses the same embeddings, labels and splits, so these gaps shift absolute numbers, not the comparison.

## 3. Methods compared

All methods buy labels from the same labeler, one call per row, and all LR proxies are identical (MiniLM-L6 embeddings, balanced class weights, threshold 0.5).

**QSB (Query-Seeded Bandit), LR proxy.** It keeps LTS's cluster bandit and changes what breaks at low prevalence:

1. 10% of the budget labels the rows nearest the query embedding, at most 3 per cluster, so positives appear in the first batch.
2. 50 k-means clusters on embeddings; each cluster's prior is set by its centroid's similarity to the query.
3. Reward = "this label was positive", which never stays at zero the way an F1 gain on a positive-poor validation set does.
4. A fresh Thompson draw for every slot of a batch of 25; inside a cluster, rows are ranked by LR probability plus a bonus for the 50 nearest neighbours of known positives.
5. 15% of every batch is uniformly random rows.

These values (50 clusters, 10% seeds, 15% random) were set in the design before any experiment; §10 tests 47 alternatives.

**QSB+BERT.** QSB's labeled rows, then a single bert-base fine-tune with LTS's recipe and the same expert set for early stopping. It tests whether a strong final classifier helps, while BERT stays out of the sampling loop.

**QSB-Auto (new).** QSB plus one prevalence check, so it does not over-exploit when positives are not rare.

- QSB's random 15% gives an unbiased estimate of the positive rate of the rows still unlabeled. A lower bound on the pool's original rate = (positives already labeled + 95% Jeffreys lower bound of that rate × rows left) / pool size.
- When the bound exceeds τ the predicate is not a needle: the random share rises to `rand_hi` for the rest of the budget.
- QSB-Auto (LR) always keeps the LR proxy. QSB-Auto (hybrid) trains the BERT proxy only when the switch fired, so needle queries stay on the fast path.

**Tuning protocol.** τ and `rand_hi` were chosen only on the 20 Newsgroups dev task, seeds 100–102, at 26%, 5%, 1% and 0.5% positives: τ = 0.02 and `rand_hi` = 0.7 (dev F1 0.533 vs QSB's 0.510; no switch at 0.5%). A first version estimated the rate from the random rows alone and never switched on Shark: QSB had already removed most positives from the pool. Fixing the estimator left the dev choice unchanged.

**AnchorAL (Lesci and Vlachos, NAACL 2024), LR proxy.** Algorithm 1 of the paper, with its defaults:

1. Anchors: up to 10 labelled rows per class, chosen by k-means++ on their embeddings.
2. Subpool: the 50 nearest unlabelled rows of each anchor (cosine), duplicates merged by average similarity, the 1,000 most similar kept.
3. Acquisition: the 25 subpool rows with the highest predictive entropy; the proxy is retrained on all labels every round.

The paper starts from labelled rows of both classes, which a new query does not have, so AnchorAL runs with two starts. **Oracle start** (the paper's setup): 5 known positives plus 95 random rows, all charged to the budget. **Query start** (fair): QSB's query seeds, with the query embedding as the only positive anchor until a positive is labelled. The paper fine-tunes BERT-base; anchoring does not depend on the model, so it uses the same LR proxy as QSB and Chung here and the comparison is between samplers.

**SEALS (Coleman et al., AAAI 2022), LR proxy.** The most-likely-positive variant. A new query has no labelled positives, so the first 10% of the budget labels the rows nearest the query, as in QSB. After that, every labelled row adds its 100 nearest neighbours to the candidate pool, and each batch of 25 takes the candidates with the highest LR probability. There are no random or exploration slots.

**LLM-written assets.** Qwen2.5-14B (temperature 0.7, seed 0) read each task's labelling definition and wrote up to 40 keywords and 20 synthetic positive examples, in one A100 run of 8 minutes (toxic 40 keywords, threat 27, severe 40, Shark 28; 20 examples each).

- **Keyword rules:** sample uniformly among rows containing at least one keyword (whole-word, case-insensitive), then at random once those run out.
- **QSB-Synth:** plain QSB, but its 10% of query seeds are the rows nearest any of the 20 synthetic examples (at most 3 per cluster) instead of the rows nearest the query.

## 4. Results with gold labels

QSB beats both papers on all three values at once in 14 of 18 settings. The four exceptions are Toxic and Shark at their natural rates, where positives are common (§12). In the needle settings it finds 2.1–28× (median 4.2×) more true positives per call than the better of the two papers. SEALS finds more positives per call than QSB but trains a weaker proxy (§7).

| Method (mean of 90 runs) | Positives per call | Kinds covered | Gold F1 | Average precision |
| --- | --- | --- | --- | --- |
| Chung (random + LR) | 0.021 | 0.45 | 0.31 | 0.36 |
| LTS (bandit + BERT) | 0.051 | 0.49 | 0.25 | 0.29 |
| Keyword rules written by Qwen | 0.036 | 0.47 | 0.21 | 0.27 |
| AnchorAL, query start | 0.098 | 0.65 | 0.40 | 0.43 |
| AnchorAL, oracle start | 0.104 | 0.73 | 0.44 | 0.45 |
| SEALS (LR) | **0.237** | 0.74 | 0.38 | 0.43 |
| **QSB (LR)** | 0.192 | 0.75 | 0.42 | 0.46 |
| **QSB+BERT** | 0.192 | 0.75 | 0.44 | 0.47 |
| QSB-Auto (hybrid) | 0.153 | 0.74 | **0.45** | **0.47** |
| QSB-Synth (Qwen's synthetic seeds) | 0.212 | **0.78** | 0.42 | 0.46 |

Paired sign tests over the 90 runs (wins–losses):

- **QSB vs LTS:** positives per call 88–2 (p = 7e-24); kinds 70–12 (p = 4e-11); F1 71–14 (p = 2e-10).
- **QSB vs Chung:** positives per call 88–1 (p = 3e-25); kinds 72–9 (p = 3e-13); F1 66–21 (p = 1e-6).
- **QSB+BERT vs LTS:** F1 74–7 (p = 3e-15). **vs Chung:** F1 73–12 (p = 8e-12).

**Both papers fail in the needle regime, each for its own reason.**

- **Chung** buys 1–5 positives with 500 random labels at 0.5% prevalence. Yet its fallback rule (training-sample accuracy within 0.1 of the LLM) keeps the proxy in 92% of runs, because 97% accuracy on a 99%-negative sample is easy. The kept proxies average F1 0.31.
- **LTS** starts with no positives. With a mostly negative validation set, the first BERT model already scores a high weighted F1, so later models rarely beat it: on average 3.1 of 10 iterations are rewarded, and in 43% of runs at most one. The bandit then samples almost blindly.

## 5. With a real LLM labeler (Qwen2.5-14B)

With every label coming from Qwen2.5-14B, the ranking holds: QSB beats both papers on all three values in 12 of 18 settings, against 14 with gold labels. Qwen is a demanding labeler: it agrees with the experts on Shark but over-calls toxicity.

| Task | Rows labelled | Qwen says yes | Precision vs human | Recall vs human | F1 vs human |
| --- | --- | --- | --- | --- | --- |
| LTS Shark (499 expert ads) | 14,990 | 611 | 0.93 | 0.85 | 0.89 |
| Toxic Conversations | 99,583 | 21,178 | 0.25 | 0.68 | 0.37 |
| Jigsaw threat | 159,571 | 2,378 | 0.17 | 0.85 | 0.28 |
| Jigsaw severe | 159,571 | 17,275 | 0.16 | 0.91 | 0.27 |

| Method, Qwen labels (mean of 90 runs) | True positives per call | Qwen-said positives per call | Kinds covered | Gold F1 |
| --- | --- | --- | --- | --- |
| Chung (random + LR) | 0.021 | 0.094 | 0.45 | 0.28 |
| LTS (bandit + BERT) | 0.050 | 0.183 | 0.57 | 0.26 |
| AnchorAL, query start | 0.056 | 0.239 | 0.48 | 0.35 |
| AnchorAL, oracle start | 0.051 | 0.205 | 0.56 | 0.35 |
| **QSB (LR)** | 0.166 | 0.444 | 0.74 | 0.39 |
| QSB+BERT | 0.166 | 0.444 | 0.74 | 0.37 |
| QSB-Auto (hybrid) | 0.112 | 0.296 | 0.67 | 0.39 |
| SEALS (LR) | **0.217** | 0.530 | **0.76** | **0.40** |
| QSB-Synth (Qwen's synthetic seeds) | 0.185 | 0.461 | 0.75 | **0.40** |
| Keyword rules written by Qwen | 0.036 | 0.141 | 0.47 | 0.14 |

- **QSB vs LTS:** true positives per call 88–1 (p = 3e-25); kinds 56–20 (p = 4e-5); F1 73–17 (p = 2e-9). **vs Chung:** 89–0, 73–7, 75–15 (all p < 1e-10).
- Two settings join the losses: Jigsaw severe natural at 2,000 labels and Toxic 1% at 2,000, both on kinds.
- False alarms hurt every adaptive sampler, because wrong rewards steer it: QSB's true positives per call drop from 0.192 to 0.166, AnchorAL's from 0.098 to 0.056. Chung samples at random and is unaffected.

## 6. Against AnchorAL

QSB finds more positives and more kinds than AnchorAL with both label sources. On F1 it ties AnchorAL's fair start with gold labels, trails its oracle start slightly, and wins with Qwen labels.

| QSB (LR) vs | Labels | Positives per call, wins–losses (mean diff.) | Kinds | Gold F1 | Settings where QSB is above on all three |
| --- | --- | --- | --- | --- | --- |
| AnchorAL, query start | gold | 66–22 (+0.094) | 55–15 (+0.100) | 43–44 (+0.013) | 6 of 18 |
| AnchorAL, query start | Qwen | 87–2 (+0.110) | 76–6 (+0.256) | 72–18 (+0.047) | 15 of 18 |
| AnchorAL, oracle start | gold | 60–29 (+0.088) | 44–27 (+0.026) | 31–55 (−0.024) | 2 of 18 |
| AnchorAL, oracle start | Qwen | 85–5 (+0.115) | 70–8 (+0.176) | 72–18 (+0.041) | 13 of 18 |

- **Why F1 is close with gold labels.** AnchorAL labels the rows the model is least sure about, which sharpens the decision boundary; QSB labels the rows most likely to be positive. QSB+BERT ties the oracle start on F1 (42–44, p = 0.91) and beats the query start (57–28, p = 0.002).
- **Why AnchorAL drops with Qwen labels.** Its true positives per call halve (0.098 → 0.056) and fall to 0.002–0.017 on Jigsaw severe. A likely cause: uncertainty sampling keeps buying the borderline rows that the LLM labels wrongly. This was not tested directly.
- **Speed.** AnchorAL's loop is cheap (entropy over a 1,000-row subpool), but its 52 s vs QSB's 60 s per query is not a fair speed comparison: AnchorAL ran on CPU nodes, while QSB's loop ran on the A100 nodes' CPUs, which were about 3× slower for this work (§11).

### QSB-Anchor: combining QSB with AnchorAL

Adding AnchorAL's uncertainty picks to QSB gives a small, non-significant F1 gain with clean labels and a significant loss with Qwen labels, so it is not a better default than plain QSB.

QSB-Anchor runs plain QSB until it has a positive and a fitted proxy. From then on, QSB fills 70% of each batch, and 30% goes to the most uncertain rows (highest LR entropy) near k-means++ anchors drawn from the positives found so far, using AnchorAL's subpool of 50 neighbours per anchor and at most 1,000 rows. The share (10, 20, 30 or 50%) and the anchor classes (positives only, or both) were picked on 20 Newsgroups only (seeds 100–102), by a rule fixed in advance: the best mean F1 among configurations keeping at least 90% of QSB's positives per call and QSB's kinds. On that dev task it kept 99% of QSB's positives per call and raised F1 from 0.510 to 0.539.

| QSB-Anchor vs plain QSB, paired over 90 runs | Positives per call | Kinds | Gold F1 | Above both papers on all three |
| --- | --- | --- | --- | --- |
| Gold labels | 39–47 (−0.015, p = 0.45) | 29–24 (+0.003, p = 0.58) | 50–36 (+0.010, p = 0.16) | 14 of 18 (QSB: 14) |
| Qwen labels | 22–65 (−0.017, p = 4e-6) | 25–35 (−0.018, p = 0.25) | 33–55 (−0.005, p = 0.03) | 13 of 18 (QSB: 12) |

- **Where it helps.** With clean labels in the two common-positive settings, F1 rises from 0.51 to 0.53 (Shark natural at 500 labels: 0.66 → 0.74). Its F1 gap to AnchorAL's oracle start shrinks from −0.024 (31–55, p = 0.01) to −0.014 (37–50, p = 0.20), no longer significant. QSB-Auto's hybrid remains the stronger fix there (F1 0.65).
- **Where it hurts.** With Qwen labels it finds fewer true positives per call in 65 of 87 decided runs. A likely cause, as for AnchorAL: the most uncertain rows are the ones the LLM labels wrongly, so the extra picks feed the bandit wrong rewards.
- **Timing.** It ran on CPU nodes while QSB's loop ran on the A100 nodes' CPUs, so the loop times (3.0 s vs 10.6 s) are not comparable. QSB-Anchor does slightly more work than QSB; the anchor search added about 0.2 s per run in a local test.

## 7. SEALS and LLM-written assets

SEALS beats QSB on true positives per call under both label sources; QSB beats SEALS on gold F1 with gold labels, and the two tie on F1 with Qwen labels. Qwen's keyword rules are far behind every adaptive sampler, while its synthetic positives make a small, significant improvement to QSB's seeds.

| QSB (LR) vs, paired over 90 runs | Labels | Positives per call, wins–losses (mean diff.) | Kinds | Gold F1 | Above both papers on all three |
| --- | --- | --- | --- | --- | --- |
| SEALS | gold | 15–72 (−0.045, p = 4e-10) | 26–39 (+0.008, p = 0.14) | 56–30 (+0.036, p = 0.007) | 12 of 18 (QSB: 14) |
| SEALS | Qwen | 6–81 (−0.051, p = 7e-18) | 24–39 (−0.028, p = 0.08) | 42–47 (−0.004, p = 0.67) | 13 of 18 (QSB: 12) |
| Keyword rules (Qwen) | gold | 83–5 (+0.156) | 73–9 (+0.284) | 69–20 (+0.206) | 7 of 18 |
| Keyword rules (Qwen) | Qwen | 88–1 (+0.130) | 69–9 (+0.269) | 82–8 (+0.248) | 3 of 18 |
| QSB-Synth | gold | 19–64 (−0.020, p = 7e-7) | 25–31 (−0.026, p = 0.50) | 43–42 (0.000, p = 1.0) | 15 of 18 |
| QSB-Synth | Qwen | 29–51 (−0.020, p = 0.02) | 26–33 (−0.010, p = 0.43) | 45–43 (−0.004, p = 0.92) | 13 of 18 |

Every keyword comparison has p < 1e-6.

**SEALS.** Its edge in positives per call holds on all four tasks: with gold labels, Jigsaw threat 0.154 vs QSB's 0.088, Jigsaw severe 0.308 vs 0.248, Toxic 0.242 vs 0.178, and Shark 0.211 vs 0.203. On the Jigsaw tasks it also covers more kinds (0.89 vs 0.76–0.83). QSB's F1 lead comes from Shark (0.75 vs 0.67) and Toxic (0.14 vs 0.11). A likely explanation, not tested by ablation: SEALS spends every label on its likeliest candidates, while QSB spends 15% on random rows and more on exploring clusters. That costs QSB positives but gives its LR proxy a more representative training sample. Its tokens per true positive are correspondingly 18% lower than QSB's (1,255 vs 1,525 with gold labels).

**Keyword rules written by Qwen.** They find 0.036 true positives per call, between Chung and LTS, and give the worst F1 of any method (0.21 gold). Two problems are visible in the assets:

- 8 of the 135 keywords came back censored with asterisks (7 of 40 for Jigsaw severe), so they never match real comments.
- On Shark it does worse than random sampling (0.008 true positives per call vs Chung's 0.022): the listings its keywords match are mostly not real shark, ray or chimaera products, which is exactly the distinction the task turns on.

**Synthetic positives.** Seeding QSB from the rows nearest Qwen's 20 examples, rather than nearest the query, finds 0.020 more true positives per call (64–19, p = 7e-7) and lifts QSB to 15 of 18 settings above both papers. F1 is unchanged. The gain comes despite errors in the examples: 5 of the 20 Shark "positives" break an explicit exclusion in the task definition (2 fossils, 2 single-tooth items, 1 sculpture), and 3 more are borderline. Synthetic positives therefore help as a starting point, but an LLM writing examples follows the obvious reading of a predicate, not its fine exclusions. The Jigsaw severe examples contain slurs, as the task requires; they are not reproduced here.

## 8. Budget curve: 500 to 5,000 labels

More labels make the problem easier for every method, so the gap narrows, but QSB stays above both papers on all three values in most settings at every budget.

| Gold labels, mean of 45 runs per cell | 500 | 1,000 | 2,000 | 5,000 |
| --- | --- | --- | --- | --- |
| True positives per call: Chung / LTS / SEALS / QSB | 0.022 / 0.044 / 0.280 / 0.221 | 0.020 / 0.066 / 0.249 / 0.204 | 0.020 / 0.058 / 0.194 / 0.163 | 0.019 / 0.054 / 0.122 / 0.106 |
| Kinds covered: Chung / LTS / SEALS / QSB | 0.32 / 0.36 / 0.59 / 0.62 | 0.41 / 0.50 / 0.80 / 0.78 | 0.58 / 0.62 / 0.90 / 0.89 | 0.75 / 0.84 / 0.97 / 0.95 |
| Gold F1: Chung / LTS / SEALS / QSB | 0.25 / 0.18 / 0.32 / 0.38 | 0.30 / 0.28 / 0.39 / 0.42 | 0.36 / 0.32 / 0.45 / 0.45 | 0.40 / 0.44 / 0.47 / 0.47 |
| Gold F1: QSB+BERT / QSB-Auto (hybrid) | 0.38 / 0.41 | 0.43 / 0.45 | 0.50 / 0.49 | 0.52 / 0.50 |
| QSB above both papers on all three (of 9 settings), gold / Qwen | 7 / 7 | 7 / 6 | 7 / 5 | 6 / 5 |

- **Positives per call.** QSB's lead over Chung falls from 10× at 500 labels to 5.4× at 5,000, because QSB has used up the easiest clusters. Chung's rate is flat by construction: random sampling finds positives at the base rate.
- **Kinds.** All methods converge: at 5,000 labels QSB covers 0.95 of the kinds, LTS 0.84 and Chung 0.75.
- **F1.** LTS gains the most from more labels (0.18 → 0.44) and at 5,000 comes within 0.03 of QSB. QSB+BERT is the best proxy from 2,000 labels on (0.52 at 5,000), so a BERT proxy is worth its cost once there are enough labelled positives.
- **SEALS** stays ahead of QSB on positives per call at every budget, and QSB's F1 lead over it shrinks from 0.06 at 500 labels to 0.01 at 2,000 and none at 5,000.
- **Qwen labels** show the same shape. QSB stays above both papers in 5 of 9 settings at 2,000 and 5,000 labels; at 5,000 its F1 is 0.41, against 0.42 for SEALS and 0.33–0.34 for the papers.

The headline budgets (500 and 2,000) are the papers' operating points and the regime the project asks about: few labels, rare positives.

## 9. QSB-Switch: one method that switches, F1 first

No single sampler topped all three values (§7, §10), so the final method has three modes. The user's requirement picks the mode; inside the default mode, the data decide. F1 is the default because it is the value a deployed proxy is judged on.

| Mode | When to use it | Engine |
| --- | --- | --- |
| **F1 (default)** | a proxy to run over the table | QSB seeded by the LLM's synthetic positives; final proxy BERT when the labeler passes an audit **and** (QSB-Auto's prevalence switch fires **or** the budget is at least 2,000 labels), LR otherwise |
| Positives per call | a review queue where found matches matter most | SEALS-style greedy exploitation of the neighbours of known positives |
| Kinds | exploring a new predicate where variety matters | QSB-Synth with an LR proxy and 5% random rows instead of 15% (chosen and confirmed by the design-value sweep, §10) |

**How the F1 rule was chosen.** Candidates were combinations of a needle-regime engine and a common-regime engine, read from the paired A100 runs. The rule with the best mean F1 on **seed 0 only** (both label sources, budgets 500 and 2,000) was frozen. Seeds 1–4 are held out, and the 1,000 and 5,000 budgets were never used for choosing. The labeler audit asks the LLM about 100 rows of LTS's expert set once per query; those 100 calls are reported separately, and the true labels of those rows must be known (§13). If fewer than half of its "yes" answers are right, the labeler is not trusted and the proxy stays LR. All of it then ran for real on the A100s: 720 runs, 12.5 A100-hours, BERT in 59% of runs.

| Gold labels, mean of 45 runs per cell | 500 | 1,000 (never used to choose) | 2,000 | 5,000 (never used to choose) |
| --- | --- | --- | --- | --- |
| **QSB-Switch F1** | **0.419** | **0.466** | **0.509** | **0.528** |
| Best other method's F1 | 0.419 (AnchorAL oracle) | 0.452 (QSB-Auto hybrid) | 0.503 (QSB+BERT) | 0.522 (QSB+BERT) |
| QSB-Switch kinds / best other | 0.65 / 0.65 | 0.82 / 0.82 | 0.90 / 0.90 | 0.96 / 0.97 (SEALS) |
| QSB-Switch positives per call / SEALS | 0.255 / 0.280 | 0.216 / 0.249 | 0.169 / 0.194 | 0.108 / 0.122 |

- **Gold labels.** QSB-Switch has the best F1 of all 13 methods at every budget: 0.464 at the headline budgets, and 0.462 on the held-out seeds 1–4, against 0.449 for QSB-Auto hybrid and 0.441 for AnchorAL's oracle start. Paired over the 90 headline runs it beats QSB-Auto hybrid on F1 59–29 (p = 0.002), QSB+BERT 54–33 (p = 0.03) and AnchorAL's oracle start 54–34 (p = 0.04). It also has the best kinds up to 2,000 labels. It is second to SEALS on positives per call, 0.212 against 0.237.
- **Qwen labels: the audit failed, and why.** F1 is 0.374, below QSB-Synth with LR (0.396) and SEALS (0.395). The audit measured Qwen's precision on the expert set, which holds about 20% positives, so Qwen looked trustworthy there (Jigsaw threat 0.94). Precision depends on prevalence: in the table, where 0.3% of rows are positive, the same answers are 0.17 precise. BERT then learned Qwen's false alarms.
- **The fix, computed offline after the fact.** Estimate the labeler's recall *r* and false-alarm rate *f* on the expert rows, then judge precision at the table's own prevalence π, estimated from QSB's random rows: precision(π) = rπ / (rπ + f(1 − π)). This would distrust Qwen on the three toxicity tasks and trust it on Shark, in line with Qwen's measured precision (0.16–0.25 vs 0.93). Its Qwen-label F1 would be 0.402, the best of all methods, and gold labels are unchanged. Because it was designed after seeing the result, it is reported as a hypothesis to confirm, not as a result.

QSB-Pool, an attempt at a single sampler for every value, is reported for completeness. It combined greedy exploitation with pseudo-negatives, tuned on 20 Newsgroups. On the test settings it reached 0.225 positives per call, 0.70 kinds and 0.395 F1. That is between SEALS and QSB, so it does not dominate either. Its kinds loss went unnoticed in tuning because on 20 Newsgroups every method covers about 93% of the kinds.

## 10. Why no method tops all three values

Two short arguments show that the three values pull apart. A fit on our runs then measures how much.

**Positives per call against kinds.** Let kind *j* be the group of positives whose rows are positive with probability *q_j* when a sampler searches there, with *q₁* the easiest. Finding at least one positive of kind *j* with probability 1 − δ needs about ln(1/δ)/*q_j* labels. Each of those labels yields *q_j* positives instead of *q₁*. With budget *B*:

```latex
\mathrm{ppc} \;\le\; q_1 \;-\; \frac{\ln(1/\delta)}{B}\sum_{j \in \text{covered},\, j \ne 1}\Big(\frac{q_1}{q_j} - 1\Big)
```

Every rare kind covered costs positives per call. The cost grows with how much harder the kind is to find (*q₁/q_j*) and shrinks as 1/*B*. That matches the budget curve (§8), where kinds converge for every method at 5,000 labels.

**Positives per call against F1.** The proxy is trained on the sampled rows but judged on the whole table. Let a region holding a share ρ of the table contain the positives, with positive rates *q₁* inside and *q₀* outside. Reaching positives per call *ppc* requires putting a share *a* = (*ppc* − *q₀*)/(*q₁* − *q₀*) of labels in that region. By Cauchy–Schwarz, the divergence between table and sample that governs learning under distribution shift (Cortes, Mansour and Mohri, NeurIPS 2010) satisfies

```latex
d_2(P_{\text{table}} \,\|\, P_{\text{sample}}) \;\ge\; \frac{(1-\rho)^2}{1-a} + \frac{\rho^2}{a}, \qquad \text{error bound} \;\propto\; \sqrt{d_2 / B}
```

As *ppc* approaches *q₁*, *a* approaches 1 and the bound grows without limit. At the extreme *ppc* = 1, every labelled row is positive, and the best any proxy can do is to say "yes" to everything: F1 = 2π/(1 + π), about 0.01 at 0.5% prevalence. Both are upper bounds. They show the guarantee weakens with exploitation, not that F1 must fall. Kinds and F1 mostly move together: a proxy cannot recognise kinds it never saw.

**Measured on our runs.** The LR-only methods were re-run on the A100 nodes, reproducing the same rows (F1 within 0.004), to record how far each labelled sample is from the test distribution. *Spread* is the Kish effective sample size of the labelled rows, importance-weighted to the test distribution over QSB's 50 k-means clusters, divided by the budget.

| Gold labels, 500 + 2,000 | Positives per call | Spread (n_eff / B) | Test share never sampled | Kinds | F1 |
| --- | --- | --- | --- | --- | --- |
| SEALS | 0.237 | 0.20 | 23% | 0.74 | 0.381 |
| QSB-Pool | 0.225 | 0.26 | 12% | 0.70 | 0.396 |
| **QSB-Switch** | 0.212 | 0.60 | 1% | **0.78** | **0.464** |
| QSB | 0.192 | 0.62 | 1% | 0.75 | 0.417 |
| AnchorAL, oracle start | 0.104 | 0.25 | 4% | 0.73 | 0.441 |
| Chung (random) | 0.021 | **0.80** | 0% | 0.45 | 0.308 |

A regression within each setting (885 gold runs; setting means removed) gives:

```latex
F_1 \approx \alpha_{\text{setting}} + 0.081\,\ln(\text{positives found}) + 0.111\,\frac{n_{\text{eff}}}{B} \quad (R^2 = 0.45), \qquad \frac{n_{\text{eff}}}{B} \approx \beta_{\text{setting}} - 0.73\,\mathrm{ppc} \quad (r = -0.31)
```

F1 rewards both finding positives and keeping the sample representative. Random sampling has the most spread and too few positives; SEALS has the most positives and the least spread. F1 peaks between them. The fit predicts QSB's F1 lead over SEALS at +0.03, against +0.036 observed. The correlation between spread and positives per call is only −0.31, so spread is not fixed by positives per call alone: it depends on *how* a sampler exploits. QSB-Switch raises positives per call through better seeds while keeping QSB's spread, which is why it leads on F1. In our data the method with the most positives per call (SEALS) and the method with the best F1 (QSB-Switch) differ at every budget. This is the empirical case for separate modes rather than one setting.

### Inside one method: QSB's design values

QSB's design values (50 clusters, 10% of the budget for seed rows with at most 3 per cluster, 15% random rows in every batch) were fixed in the design before any experiment and never tuned. To test them, QSB-Synth (the F1 mode's sampler) with an LR proxy was re-run with one value changed at a time: 47 values, all 9 settings, budgets 500 and 2,000, five seeds and both label sources, 8,460 runs and 4.6 CPU-hours. Every default point reproduced the earlier QSB-Synth runs exactly.

![QSB-Synth with one design value changed. Rows: clusters, seed share (solid: the designed cap of 3 seed rows per cluster; dashed: no cap), random share, seed cap. Blue: gold labels; orange: Qwen labels. Band: 95% CI of the paired difference from the default on the same run.](sweep_curves.png){width=100%}

| Design value (mean of 90 runs) | Positives per call | Kinds | Gold F1, gold labels | Gold F1, Qwen labels |
| --- | --- | --- | --- | --- |
| **Defaults** (50 clusters, 10% seeds, 15% random) | 0.212 | 0.78 | 0.417 | 0.396 |
| 5 clusters | 0.220 | 0.73 | 0.401 | 0.372 |
| 300 clusters | 0.173 | 0.77 | 0.427 | 0.386 |
| No seed rows | 0.196 | 0.75 | 0.414 | 0.393 |
| 50% seed rows, no cap | 0.160 | 0.74 | 0.413 | 0.351 |
| 0% random | **0.235** | 0.80 | 0.413 | 0.405 |
| 5% random | 0.229 | **0.81** | 0.415 | **0.409** |
| 30% random | 0.189 | 0.76 | **0.432** | 0.395 |
| 100% random | 0.028 | 0.51 | 0.369 | 0.304 |

- **Random share is the value that matters, and it reproduces the trade-off inside one method.** Going from 15% to 0% random raises positives per call by 0.023 ± 0.007 and kinds by 0.022 ± 0.014 with F1 unchanged. Going up to 30% raises gold-label F1 by 0.016 ± 0.013 but costs 0.023 positives per call. Past 50% every value falls; at 100% the sampler is close to random sampling, and F1 drops by 0.048 with gold labels and 0.091 with Qwen labels. With Qwen labels F1 starts falling earlier, from about 10% random. A likely reason, not tested separately: in a needle table most of Qwen's "yes" answers on random rows are false alarms.
- **Clusters set the balance between positives and kinds.** Five clusters lose 0.052 ± 0.023 of the kinds and 0.016 ± 0.008 F1. Three hundred lose 0.039 ± 0.011 positives per call. Between about 30 and 100 clusters kinds and F1 are flat while positives per call falls slowly (0.218 to 0.201); 50 is inside that range.
- **Seeds help, in a wide range.** No seed rows costs 0.016 ± 0.008 positives per call. Anything from 2.5% to 20% of the budget performs about alike (positives per call within 0.02, F1 within 0.01). Without the cap, larger shares hurt: at 50%, positives per call falls by 0.052, kinds by 0.037 and Qwen-label F1 by 0.044. The cap of 3 seed rows per cluster limits seeding to 150 rows, so the default "10%" is really 7.5% at 2,000 labels; removing the cap changes no value by more than about 0.01.
- **Held-out check, as for QSB-Switch.** For each curve, the value with the best F1 on seed 0 was compared with the default on seeds 1–4. None beats the default on the paired test. The closest is 150 clusters: mean F1 0.414 against 0.403, but 72–71 runs. The 30% random share was not chosen on seed 0 (20% was, and lost 60–77). The F1 mode keeps its defaults, which also leave enough random rows for the prevalence switch it was tuned with.
- **The kinds mode changes.** Chosen on seed 0 for kinds instead of F1, 5% random gives 0.034 more kinds on seeds 1–4 (57–22, p = 1e-4) with F1 unchanged. The kinds mode of QSB-Switch therefore uses 5% random rows (§9). Only budgets 500 and 2,000 were tested.
- **SEALS still has the most positives per call.** With 0% random, QSB-Synth comes within 0.002 of SEALS (0.235 vs 0.237) and has more kinds (0.80 vs 0.74) and a higher F1 (0.413 vs 0.381). SEALS still wins the paired comparison on positives per call, 58–30 (p = 0.004), and stays the positives mode.

## 11. Speed and token spend

On an A100, QSB needs 60 s per query against LTS's 196 s (3.3× faster), and 13 s against 196 s once the table's embeddings exist (15×). Every method spends about the same tokens per label, but QSB needs 3.3× fewer tokens per true positive than LTS and 8.8× fewer than Chung; SEALS, which finds the most positives, needs 18% fewer than QSB.

| Method (gold labels, mean of 90 runs, seconds) | Table embedding | Prep (clusters) | Sampling loop | Final training | Proxy over the table | Total | Per query, embeddings reused |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Chung (random + LR) | 46 | 0 | 0.03 | 0.2 | 0.01 | **47** | 0.2 |
| AnchorAL, query start (CPU node) | 46 | 2 | 3.1 | 0.01 | 0.00 | **52** | 5.1 |
| SEALS (CPU node) | 46 | 0 | 3.1 | 0.01 | 0.00 | **50** | 3.1 |
| QSB (LR) | 46 | 2 | 10.6 | 0.2 | 0.01 | **59** | 13.0 |
| QSB-Auto (hybrid) | 46 | 2 | 10.0 | 4.0 | 5.1 | **68** | 21.2 |
| QSB+BERT | 46 | 2 | 10.6 | 21.0 | 36.5 | **117** | 70.4 |
| LTS (bandit + BERT) | – | 55 (LDA) | 104 | in loop | 36.5 | **196** | 196 |

- **Embedding:** MiniLM-L6 on the A100 takes 2.6 s for Shark, 46 s for Toxic and 93 s for Jigsaw, once per table. Chung et al. pre-compute and reuse embeddings across queries; the last column is that case.
- **LTS's cost is BERT in the loop:** 73 s of BERT inference over the drawn clusters and 31 s of fine-tuning, summed over its 10 rounds, plus 55 s of LDA and a 36 s final BERT pass over the table. The paper itself reports 0.77–4.81 hours per task.
- **The A100 narrows the gap.** On the laptop RTX 4060 the end-to-end ratio was 8×, because a faster GPU speeds BERT up far more than the LR methods. The LR loops run on shared CPU cores here, so QSB's loop is slower than on the laptop (10.6 s vs 1.6 s). AnchorAL, SEALS, the keyword and synthetic-seed baselines and QSB-Anchor ran on separate CPU nodes, where loops of the same kind took 1–3 s (QSB-Synth, which is QSB with different seeds, took 1.3–2.1 s there against QSB's 10.6 s on the A100 nodes), so their loop times are not comparable with QSB's.
- **LLM time is the same for every method,** since all buy the same number of labels: 0.0127 s per row batched for Qwen2.5-14B on one A100 (about 16 s per run), or 0.50 s median latency per serial Gemini call.

**Tokens.** Qwen's tokenizer counted the exact prompt and answer tokens of every row a method bought: 266–289 per call (one row per prompt, 1–2 answer tokens), about 133k per run at 500 labels and 532k at 2,000. Labelling all 434k rows once took 123M tokens and 1.3 A100-hours. The free-tier Gemini calibration (476 calls) gave 165–225 prompt tokens plus 0.22–0.35 per character, consistent with these counts.

| LLM tokens per true positive found (all runs pooled) | Gold labels | Qwen labels |
| --- | --- | --- |
| Chung (random + LR) | 13,367 | 13,367 |
| LTS (bandit + BERT) | 4,959 | 5,157 |
| AnchorAL, query start | 2,841 | 6,124 |
| AnchorAL, oracle start | 2,641 | 6,273 |
| Keyword rules written by Qwen | 9,658 | 9,658 |
| **SEALS (LR)** | **1,255** | **1,447** |
| QSB (LR) | 1,525 | 1,869 |
| QSB-Synth | 1,420 | 1,681 |
| QSB-Auto (hybrid) | 1,892 | 2,904 |

Pooled = total tokens / total true positives over the 90 runs. A mean of per-run ratios is dominated by runs that find one or two positives, so it is not used. At Gemini Flash-Lite prices a run costs a few US cents; LTS's paper reports $0.02 per GPT-4 label, or $10 per 500-label run.

## 12. Where QSB loses and what QSB-Auto fixes

With gold labels QSB loses only where positives are common, and QSB-Auto's hybrid recovers the F1 there: it beats the better paper's F1 by 0.04–0.08 in all four common-positive cells. It does not fully recover kinds on Shark at 500 labels.

| Setting (gold labels) | Labels | Chung F1 / kinds | LTS | QSB (LR) | QSB-Auto (hybrid) |
| --- | --- | --- | --- | --- | --- |
| Toxic natural 7.9% | 500 | 0.30 / 0.86 | 0.06 / 0.86 | 0.26 / 0.94 | **0.38 / 0.93** |
| Toxic natural 7.9% | 2,000 | 0.34 / 1.00 | 0.53 / 1.00 | 0.30 / 1.00 | **0.57 / 1.00** |
| Shark natural 5.5% | 500 | 0.74 / 0.75 | 0.74 / 0.74 | 0.66 / 0.73 | **0.80** / 0.63 |
| Shark natural 5.5% | 2,000 | 0.77 / 0.95 | 0.79 / 0.96 | 0.82 / 0.95 | **0.83 / 0.96** |
| Jigsaw severe natural 1.9% | 500 | 0.41 / 0.39 | 0.30 / 0.64 | 0.41 / 0.84 | 0.41 / 0.80 |
| Jigsaw severe natural 1.9% | 2,000 | 0.38 / 0.87 | 0.35 / 0.82 | 0.48 / 1.00 | 0.48 / 1.00 |

- **Why QSB loses there.** Every bought positive is rewarded, so when positives are everywhere the bandit mines a few rich clusters. The LR proxy is then trained on a positive-heavy, unrepresentative sample, and F1 suffers. QSB still finds 1.6–5.6× more true positives per call than the better paper in these cells.
- **The switch with gold labels** fired on every Toxic and Shark natural run, on 1 of 10 Jigsaw severe natural runs, and on no needle-setting run. Needle queries therefore keep plain QSB and its cost; the hybrid's BERT runs only after a switch (68 s mean vs QSB's 59 s).
- **The switch with Qwen labels** fired on every Toxic and Jigsaw severe run, including the 0.5% and 1% needle settings. The prevalence bound is computed from the labeler's answers, and Qwen says yes to 21% of Toxic and 11% of Jigsaw severe rows. Those false switches cut QSB-Auto's true positives per call outside the two common-positive settings from 0.099 (plain QSB) to 0.065. A bound corrected for the labeler's measured false-positive rate would avoid this; it was not tested.

## 13. Limitations and threats to validity

- **Seeds.** Five seeds per setting, 90 paired runs per method and label source. Sign tests over those runs carry the main claims; single-setting differences of a few points are within seed noise.
- **The LLM labeler.** Qwen2.5-14B, not the papers' Gemini 2.5 Flash (closed to new API keys) or GPT-4. It over-calls toxicity (precision 0.16–0.25), so a stronger labeler may change the size of the gaps. Real Gemini calls were limited to 476 on a free-tier key.
- **Not the papers' exact systems.** MiniLM-L6 replaces Gecko and MPNet for every embedding method, and AnchorAL and SEALS run with an LR proxy instead of their papers' models. LTS's paper reports Shark F1 0.87 at 2,000 labels, against 0.79 here. We compare sampling strategies under identical labels and data, not the full published systems.
- **Shark's pool labels are not human labels.** Only Shark's 499 test ads were labelled by experts; its pool uses the labels shipped with LTS's data. Shark's F1 is therefore measured against people, but its positives per call and kinds (3 of the 9 settings) are measured against those shipped labels. On the six Toxic and Jigsaw settings all three values use human labels.
- **Generous to the baselines.** LTS gets a free 500-row expert set with up to 20% positives (its budget does not pay for it), dynamic padding and fp16; its released code also uses that set for early stopping and reward, a mild leak that helps it. AnchorAL's oracle start is handed 5 known positives.
- **Timing.** Wall-clock on shared A100 nodes, excluding queueing and node start-up; the LR loops ran on shared CPU cores. The ratios between methods matter more than the absolute seconds.
- **Human labels inside QSB-Switch.** Plain QSB needs no human labels. QSB-Switch's labeler audit needs 100 rows with known labels per query, and its BERT route uses the 500-row validation set to decide when to stop training. A deployment would need a person to label those rows, as LTS assumes about 500 expert labels per task. Here they come from the pool's gold labels (on Shark, the labels shipped with LTS).
- **QSB-Switch** was chosen on seed 0 of the same test settings, not on a separate task, because 20 Newsgroups cannot measure kinds. Seeds 1–4 and the 1,000 and 5,000 budgets are its clean test. Its labeler audit failed with Qwen (§9), and the prevalence-corrected audit has been evaluated offline only.
- **QSB-Auto** was designed after seeing where QSB lost on the laptop's seed 0, with its two parameters tuned only on 20 Newsgroups. Seeds 1–4 on the A100 are fresh confirmation with gold labels, but its switch trusts the labeler's answers and misfires with an over-calling LLM (§12).
- **Not the best sampler on every value.** SEALS finds more true positives per call than QSB, with both label sources and at every budget. QSB's advantage over it is gold F1 with gold labels, and that advantage is gone with Qwen labels and at 2,000 labels or more.
- **Budget.** The advantage over both papers is largest at the small budgets the papers use. At 5,000 labels LTS's F1 comes within 0.03 of QSB's.
- **LLM-written assets** come from one Qwen run (temperature 0.7, seed 0). Another run or a stronger LLM may write better keywords and examples; the Shark violations were judged by hand against the task definition.
- **Hardware for timing.** The LR-only methods (AnchorAL, SEALS, keywords, QSB-Synth, QSB-Anchor) ran on CPU nodes about 3× faster for this work than the A100 nodes' CPUs that ran QSB's loop, so their loop times are not comparable with QSB's. Many budget-curve tasks were requeued after a Burst scheduler outage; finished runs were skipped on restart, and all 4,320 runs completed.

## 14. Conclusion

The answer to the project's question is yes for needles, at query-engine speed, against both papers. With gold labels QSB beats both Chung et al. and LTS on positives per call, kinds and gold F1 in 14 of 18 settings, and in every setting with at most 1% positives. It runs 3.3× faster than LTS end to end, and 15× once embeddings exist. With a real, noisy LLM labeler it still wins in 12 of 18 settings, and it beats AnchorAL on positives and kinds everywhere. The lead narrows with more labels but holds in 6 of 9 settings at 5,000.

No single method tops all three values, and §10 shows why. SEALS, which only exploits the neighbourhoods of labelled rows, finds the most positives per call, but its narrow sample costs F1. The final method, QSB-Switch, therefore switches between modes and puts F1 first. With gold labels it has the best F1 of all 13 methods at every budget, the best kinds up to 2,000 labels, and the second-best positives per call. Qwen's synthetic positives are a cheap improvement to QSB's seeds; its keyword rules are not usable as written.

The recommended pipeline is QSB-Switch in its F1 mode: QSB seeded from LLM-written examples, an LR proxy for needle queries at small budgets, and one BERT fine-tune when positives are common or the budget is large and the labeler passes the audit. Its positives and kinds modes serve users who need those values first. Next steps:

1. **A prevalence-corrected labeler audit, run for real:** judge the LLM's precision at the table's prevalence, not on the positive-rich expert set. Offline it lifts QSB-Switch's Qwen-label F1 from 0.374 to 0.402, the best of all methods.
2. **QSB-Anchor:** tested (§6) and not a better default. Using its uncertainty picks only after QSB-Auto's switch fires might keep the clean-label F1 gain without the noisy-label loss.
3. **A labeler-aware prevalence switch:** correct QSB-Auto's bound for the labeler's false-alarm rate, so that it stops switching on needle queries under an over-calling LLM.
4. **A stronger labeler and new datasets,** to confirm the gaps and QSB-Auto's settings outside the data that shaped them.

## Related work

**Proxies and semantic operators.** Chung et al. [1] put LLM-labelled proxies into BigQuery and AlloyDB, building on the proxy idea of UQE [3]. LOTUS [4] adds model cascades with accuracy guarantees, Abacus [5] optimises the cost of semantic operator plans, BARGAIN [6] processes data with LLMs under guarantees, and FrugalGPT [7] cascades LLMs of different cost. The older database line used cheap proxies for expensive models over video and other unstructured data: NoScope [8], probabilistic predicates [9], SUPG's approximate selection with guarantees [10] and TASTI's embedding clusters shared across queries [11]. All of these take a labelled sample as given; this project studies how to draw that sample when positives are rare.

**Finding rare positives.** Attenberg and Provost [12] argue for search rather than active learning under extreme imbalance, which is QSB's choice: it rewards finding a positive, not reducing uncertainty. SEALS [13] restricts the candidate pool to nearest neighbours of labelled rows, the idea behind QSB's neighbour bonus; AnchorAL [14] does the same with class anchors and uncertainty sampling, the classic active-learning criterion surveyed by Settles [15]. Both are baselines here. LTS [2] and QSB both choose clusters with Thompson sampling, evaluated empirically by Chapelle and Li [16].

**Evaluation with few labels, and LLMs as labelers.** Active testing [17] estimates model quality from few, well-chosen labels, the problem behind Chung's fallback rule. LLM labels can beat crowd workers [18], yet LTS shows that their quality depends strongly on the LLM; Qwen's over-calling of toxicity (§5) is a case in point. Class weighting, used by every LR proxy here, is the standard remedy for imbalance [19].

## References

1. Chung et al. 100x Cost & Latency Reduction: Performance Analysis of AI Query Approximation using Lightweight Proxy Models. SIGMOD 2026. [arXiv 2603.15970](https://arxiv.org/abs/2603.15970)
2. Barbosa et al. A Cost-Effective LLM-based Approach to Identify Wildlife Trafficking in Online Marketplaces. SIGMOD 2025. [arXiv 2504.21211](https://arxiv.org/abs/2504.21211), [code](https://github.com/VIDA-NYU/LTS)
3. Dai et al. UQE: A Query Engine for Unstructured Databases. NeurIPS 2024.
4. Patel et al. Semantic Operators and Their Optimization (LOTUS). PVLDB 18, 2025.
5. Russo et al. Abacus: A Cost-Based Optimizer for Semantic Operator Systems. 2025.
6. Zeighami, Shankar, Parameswaran. Cut Costs, Not Accuracy: LLM-Powered Data Processing with Guarantees (BARGAIN). Proc. ACM Manag. Data.
7. Chen, Zaharia, Zou. FrugalGPT. TMLR 2024.
8. Kang et al. NoScope: Optimizing Neural Network Queries over Video at Scale. PVLDB 2017.
9. Lu et al. Accelerating Machine Learning Inference with Probabilistic Predicates. SIGMOD 2018.
10. Kang et al. Approximate Selection with Guarantees using Proxies (SUPG). PVLDB 2020.
11. Kang et al. TASTI: Semantic Indexes for Machine Learning-based Queries over Unstructured Data. SIGMOD 2022.
12. Attenberg and Provost. Why Label When You Can Search? KDD 2010.
13. Coleman et al. Similarity Search for Efficient Active Learning and Search of Rare Concepts (SEALS). AAAI 2022.
14. Lesci and Vlachos. AnchorAL: Computationally Efficient Active Learning for Large and Imbalanced Datasets. NAACL 2024. [ACL Anthology](https://aclanthology.org/2024.naacl-long.467/)
15. Settles. Active Learning Literature Survey. University of Wisconsin–Madison, 2009.
16. Chapelle and Li. An Empirical Evaluation of Thompson Sampling. NeurIPS 2011.
17. Kossen et al. Active Testing: Sample-Efficient Model Evaluation. ICML 2021.
18. Gilardi, Alizadeh, Kubli. ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks. PNAS 2023.
19. He and Garcia. Learning from Imbalanced Data. IEEE TKDE 2009.

## Appendix: reproducibility

Code lives in `QSB_work/` (local conda environment `QSB_work/env`); the reported numbers come from NYU Burst (A100 40 GB, partition `c12m85-a100-1`; CPU partition `n2c48m24`), in a conda environment pinned to vLLM 0.8.5.post1, transformers 4.51.3 and torch 2.6. The QSB repository is pinned at commit 21eaf82. Measured A100 compute, summed over runs with each table embedding counted once: 18 hours for the headline runs, 28 hours for the budget curve, 1.3 hours for Qwen's labels and 8 minutes for Qwen's keywords and examples, and 12.5 hours for QSB-Switch: about 60 A100-hours in all (queueing, model loading and requeues not counted). The design-value sweep used 4.6 CPU-hours and no GPU.

| File | What it is |
| --- | --- |
| `repro/run_repro.py` | Runs all 13 methods on the 9 settings at any budget; one CSV per (task, rate, seed); records sample spread (n_eff, uncovered test share, d2) |
| `repro/qsb_switch.py`, `repro/switch/select_rule.py` | QSB-Switch sampler (synthetic seeds + prevalence switch) and its seed-0 rule selection (`rule_choice.json`) |
| `repro/qsb_pool.py`, `repro/dev_pool.py`, `repro/dev_proxy.py` | QSB-Pool and its 20 Newsgroups dev sweeps (a negative result, §9) |
| `repro/gen_llm_assets.py` | Qwen2.5-14B writes keywords and synthetic positives from each task's labelling definition |
| `repro/extra_baselines.py` | QSB-Synth sampler; SEALS and keyword sampling come from the QSB repository's `nhs/samplers.py` |
| `repro/lts_bert.py` | Faithful LTS: LDA topics, one-cluster Thompson sampling, F1-gain reward, continued bert-base fine-tuning |
| `repro/anchoral.py` | AnchorAL selection (class anchors, kNN subpool, entropy), oracle and query starts |
| `repro/qsb_auto.py` | QSB-Auto sampler (depletion-corrected prevalence bound, switch to a higher random share) |
| `repro/qsb_anchor.py, repro/dev_anchor.py` | QSB-Anchor sampler and its 20 Newsgroups dev sweep |
| `repro/label_vllm.py` | Qwen2.5-14B labels for every row through vLLM, resumable shards, exact token counts |
| `repro/hpc_prep.py` | A100 MiniLM embeddings (timed) and shared cluster caches |
| `repro/summarize_hpc.py` | Means, wins, paired sign tests, pooled tokens per true positive |
| `hpc_full/hpc/*.sh`, `*.sbatch` | Setup, labelling, experiment and summary jobs for Burst |
| `hpc_results/unz/results/` | Per-run CSVs from the A100 runs; `all_hpc.csv`, `summary_hpc.md`, `per_setting_hpc.csv` |
| `repro/sweep/plot_sweep.py` | Design-value sweep: curves, tables and the seed-0 / seeds 1–4 check (`results/sweep_summary/`) |
| `deck/prep_hpc.py`, `deck/build_hpc.js` | Numbers and slides for the presentation |

```bash
# on Burst, from /scratch/$USER/p6_llm/p6
bash hpc/run_all.sh <account>     # setup -> Qwen labels -> experiments (A100) + AnchorAL (CPU) -> summary
bash hpc/resume.sh <account>      # same, without the setup job; finished label shards are skipped
bash hpc/run_extra.sh <account>   # Qwen keywords + synthetic positives (A100), then SEALS / keywords / QSB-Synth (CPU)
bash hpc/run_budget.sh <account>  # budget curve at 1,000 and 5,000 labels (A100 + CPU arrays) -> summary
bash hpc/run_switch.sh <account>  # QSB-Switch at all budgets (A100) + sample-spread reruns (CPU) -> summary
bash hpc/run_sweep.sh <account>   # design-value sweep: 47 values of QSB-Synth (CPU, 40 tasks) -> summary
# locally, on the downloaded p6_results.zip
P6_RESULTS_ROOT=hpc_results/unz env/python.exe repro/summarize_hpc.py qwen2.5-14b
env/python.exe repro/sweep/plot_sweep.py hpc_results/unz_sweep/results
```

The Gemini key used for calibration is read from a local file named in `GEMINI_KEY_FILE` and is never printed or stored in results.
