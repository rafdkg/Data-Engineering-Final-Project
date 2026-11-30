---
title: "Finding Rare Positives at Query-Engine Speed: QSB and QSB-Switch"
subtitle: "Project 6, Direction B · NYU Data Engineering · Short paper · 29 November 2026"
---

## Abstract

A semantic filter can be made cheap by having an LLM label a small sample and training a proxy classifier on it. When positives are rare, a random sample holds too few of them and the proxy fails. We ask whether a sampler can beat both Chung et al. (SIGMOD 2026, random sampling) and LTS (SIGMOD 2025, a cluster bandit with BERT) on positives found per LLM call, distinct kinds of positives found, and gold-label F1, at query-engine speed. We re-implemented both papers, AnchorAL and SEALS, and compared them with our Query-Seeded Bandit (QSB) on four datasets, nine positive rates (0.3–7.9%), budgets of 500 to 5,000 labels and five seeds, with gold labels and with Qwen2.5-14B as a real labeler, on NYU's A100 cluster.

With gold labels QSB beats both papers on all three values in 14 of 18 settings, finds 9.2× more true positives per call than Chung and 3.8× more than LTS, and runs 3.3× faster than LTS. No method tops all three values: we give a bound for each pair and a fit on 885 runs showing that finding more positives per call by narrowing the sample costs kinds and F1. Our final method, QSB-Switch, has three modes and puts F1 first. It has the best gold-label F1 of 13 methods at every budget (0.464 at the headline budgets, 0.528 at 5,000 labels). With Qwen labels its labeler check failed; we explain why and propose a fix that still needs a real run.

## 1. Problem and claim

`WHERE AI.IF('the ad sells a real shark product', title)` costs one LLM call per row. Chung et al. label 200–1,000 random rows, train a logistic regression (LR) proxy on embeddings and run it on the table, 100× cheaper than the LLM, but call the rare-positive case "near impossible" and fall back to the LLM. LTS finds rare positives with a Thompson-sampling bandit over topic clusters and a BERT classifier retrained every round, but needs hours per task. Neither is both fast and good at finding needles.

**Hypothesis.** When positives are at most a few percent of rows, a cluster bandit that starts from the query, rewards every positive it finds and keeps a millisecond LR proxy in its loop will find more, and more varied, positives per LLM call than random sampling or an F1-rewarded BERT bandit, and will train a better proxy, in seconds.

**Contributions.**

1. A same-data reproduction of Chung et al., LTS, AnchorAL and SEALS on the QSB benchmark, with gold and real-LLM labels (4,320 runs).
2. QSB, which supports the hypothesis in 14 of 18 settings with gold labels and 12 of 18 with Qwen labels.
3. A proof sketch and a measured relation showing that the three values cannot all be maximised at once.
4. QSB-Switch, a three-mode method with the best F1 of all 13 methods at every budget, chosen on one seed and tested on the rest.

## 2. Setup

| Dataset | Rows | Positive = | Positive rates run |
| --- | --- | --- | --- |
| Toxic Conversations (MTEB, Chung's benchmark) | 99,583 | human toxicity label | 7.9% (natural), 1%, 0.5% |
| Jigsaw threat (naturally rare) | 159,571 | threat | 0.30% (natural) |
| Jigsaw severe (naturally rare) | 159,571 | threat, identity hate or severe toxic | 1.9% (natural), 0.5% |
| LTS Shark (nuanced predicate) | 14,990 | real shark, ray or chimaera product, with the task's exclusions | 5.5% (natural), 1%, 0.5% |

- **Budgets.** 500 and 2,000 LLM labels (the papers' operating points), plus 1,000 and 5,000 for a budget curve. Five seeds each: 90 paired runs per method and label source at the headline budgets.
- **Labels.** Every method buys from the same answers. *Gold*: human labels on Toxic and Jigsaw. On Shark only the 499 expert-labelled test ads have human labels; its pool uses the labels shipped with LTS's data, so Shark's positives per call and kinds are counted against those, while its F1 is against the experts. *Qwen*: Qwen2.5-14B-Instruct answered every row once (vLLM, temperature 0, few-shot yes/no prompts).
- **Test set.** A stratified 30% holdout that no sampler may label (Shark: the 499 expert ads).
- **Metrics.** *Positives per call* = true positives among the rows bought / LLM calls, counted with gold labels so an LLM's false alarms cannot inflate it. *Kinds* = share of 20 k-means clusters of the pool's gold positives that the labelled rows hit. *F1* = positive-class F1 of the final proxy on the test set. Wall-clock time and exact token counts.
- **Deviations.** Qwen replaces Gemini and GPT-4; MiniLM-L6 replaces Gecko and MPNet for all methods; AnchorAL and SEALS use the same LR proxy as QSB, so samplers are compared, not classifiers. LTS gets a free 500-row validation set with up to 20% positives, as in its paper. Our reproduction lands below the published proxies (Chung 0.10 macro F1, LTS 0.08 F1), most likely from the smaller embedding and different labeler; every method shares these conditions.

## 3. Methods

**Baselines.** *Chung*: random sample, LR with balanced class weights, and its fallback rule. *LTS*: LDA clusters, Thompson sampling, BERT fine-tuned every iteration, reward = F1 improvement on the validation set. *AnchorAL*: uncertainty sampling in a subpool around labelled anchors, from the paper's oracle start (5 known positives) or a fair query start. *SEALS*: each labelled row adds its 100 nearest neighbours to the candidates; each batch takes the most likely positives. *Keyword rules* and *synthetic positives* written by Qwen from the task definition.

**QSB (Query-Seeded Bandit).** LTS's bandit, changed where it breaks at low prevalence:

1. 10% of the budget labels the rows nearest the query embedding (at most 3 per cluster), so positives appear in the first batch.
2. 50 k-means clusters; each cluster's prior follows its centroid's similarity to the query.
3. Reward = "this label was positive", which cannot stall the way an F1 gain on a positive-poor validation set does.
4. A fresh Thompson draw per slot of a 25-row batch; inside a cluster, rows rank by LR probability plus a bonus near known positives. 15% of every batch is random.

These design values were set before any experiment and tested afterwards (§6).

**QSB-Switch (final method).** Three modes, chosen by what the user needs; F1 is the default.

| Mode | Use | Engine |
| --- | --- | --- |
| **F1 (default)** | a proxy to run over the table | QSB seeded from 20 LLM-written synthetic positives. Final proxy: BERT if the labeler passes an audit and (positives are common or the budget is at least 2,000); LR otherwise |
| Positives per call | a review queue | SEALS-style exploitation of the neighbours of known positives |
| Kinds | exploring a new predicate | QSB seeded from synthetic positives, LR proxy, 5% random rows |

"Positives are common" is a prevalence switch: QSB's random rows give a 95% Jeffreys lower bound on the positive rate, and the switch fires when it exceeds 2% (tuned on 20 Newsgroups only). The audit asks the LLM about 100 rows whose true labels are known and trusts it if at least half of its "yes" answers are right. The rule was chosen on **seed 0 only**; seeds 1–4 and the 1,000 and 5,000 budgets were never used to choose it.

## 4. Results with gold labels

| Method (mean of 90 runs, budgets 500 + 2,000) | Positives per call | Kinds covered | Gold F1 |
| --- | --- | --- | --- |
| Chung (random + LR) | 0.021 | 0.45 | 0.31 |
| LTS (bandit + BERT) | 0.051 | 0.49 | 0.25 |
| Keyword rules (Qwen) | 0.036 | 0.47 | 0.21 |
| AnchorAL, oracle start | 0.104 | 0.73 | 0.44 |
| SEALS (LR) | **0.237** | 0.74 | 0.38 |
| QSB (LR) | 0.192 | 0.75 | 0.42 |
| QSB+BERT | 0.192 | 0.75 | 0.44 |
| **QSB-Switch (F1 mode)** | 0.212 | **0.78** | **0.46** |

- **QSB against the papers.** Paired wins–losses against LTS: positives per call 88–2, kinds 70–12, F1 71–14; against Chung: 88–1, 72–9, 66–21 (all p < 1e-5). QSB is above both papers on all three values in 14 of 18 settings and in every setting with at most 1% positives. Its only losses are Toxic and Shark at their natural rates, where positives are common.
- **Why the papers fail on needles.** Chung's 500 random labels hold 1–5 positives at 0.5% prevalence, yet its fallback rule keeps the proxy in 92% of runs, because 97% accuracy on a 99%-negative sample is easy; those proxies average F1 0.31. LTS starts with no positives, so its first model already scores a high weighted F1 on a mostly negative validation set and later rounds rarely earn a reward (3.1 of 10 on average): the bandit samples almost blindly.
- **QSB-Switch** beats QSB-Auto (QSB with the prevalence switch and BERT after it) on F1 59–29 (p = 0.002), QSB+BERT 54–33 (p = 0.03) and AnchorAL's oracle start 54–34 (p = 0.04). On the held-out seeds 1–4 its F1 is 0.462, against 0.449 for the best other method.
- **SEALS** finds the most positives per call, but trains a weaker proxy than QSB (F1 56–30 paired runs for QSB). Section 6 explains why.

## 5. With a real LLM labeler

Qwen agrees with the experts on Shark (precision 0.93, recall 0.85) but over-calls toxicity (precision 0.16–0.25). QSB still beats both papers on all three values in 12 of 18 settings: true positives per call 0.166 against LTS's 0.050 and Chung's 0.021, and gold F1 0.39 against 0.26 and 0.28. False alarms mislead every adaptive sampler, because wrong answers become wrong rewards; random sampling is unaffected. SEALS (F1 0.40) and QSB seeded by synthetic positives (0.40) tie for the best F1.

**QSB-Switch's audit failed here.** Its Qwen-label F1 is 0.374, below plain QSB-Synth (0.396). The audit measured Qwen on the expert set, which holds about 20% positives, so Qwen looked trustworthy (Jigsaw threat: 0.94 precision). In the table, where 0.3% of rows are positive, the same answers are only 0.17 precise, and BERT learned the false alarms. Precision depends on prevalence. A corrected audit estimates the labeler's recall *r* and false-alarm rate *f* on the expert rows and judges precision at the table's own prevalence π:

```latex
\text{precision}(\pi) = \frac{r\pi}{r\pi + f(1-\pi)}
```

Applied offline to the existing runs, it distrusts Qwen on the three toxicity tasks, trusts it on Shark, and gives the best Qwen-label F1 of all methods (0.402). It was designed after seeing the failure, so it is a hypothesis to confirm with a fresh run, not a result.

## 6. Why no method tops all three values

**Positives per call against kinds.** Let kind *j* yield positives at rate *q_j* where a sampler searches for it, with *q₁* the easiest. Covering kind *j* with probability 1 − δ needs about ln(1/δ)/*q_j* labels, each of which yields *q_j* positives instead of *q₁*. With budget *B*:

```latex
\mathrm{ppc} \;\le\; q_1 \;-\; \frac{\ln(1/\delta)}{B}\sum_{j \in \text{covered},\, j \ne 1}\Big(\frac{q_1}{q_j} - 1\Big)
```

Every rare kind covered costs positives per call; the cost shrinks as 1/*B*, which is why kinds converge for every method at 5,000 labels.

**Positives per call against F1.** The proxy is trained on the sample but judged on the table. If positives sit in a region holding a share ρ of the table, with rates *q₁* inside and *q₀* outside, reaching *ppc* puts a share *a* = (*ppc* − *q₀*)/(*q₁* − *q₀*) of labels there. By Cauchy–Schwarz, the divergence that governs learning under distribution shift (Cortes, Mansour and Mohri, 2010) satisfies

```latex
d_2(P_{\text{table}} \,\|\, P_{\text{sample}}) \;\ge\; \frac{(1-\rho)^2}{1-a} + \frac{\rho^2}{a}, \qquad \text{error bound} \;\propto\; \sqrt{d_2 / B}
```

As *ppc* approaches *q₁* the bound grows without limit. At *ppc* = 1 every labelled row is positive and the best proxy says "yes" to everything: F1 = 2π/(1 + π), about 0.01 at 0.5% prevalence. These are upper bounds: they show the guarantee weakens, not that F1 must fall.

**Measured.** We re-ran the LR-only methods (same rows, F1 within 0.004) to record each sample's *spread*: the Kish effective sample size of the labelled rows, importance-weighted to the test distribution over 50 clusters, divided by *B*.

| Gold labels, 500 + 2,000 | Positives per call | Spread (n_eff / B) | Test share never sampled | F1 |
| --- | --- | --- | --- | --- |
| SEALS | 0.237 | 0.20 | 23% | 0.381 |
| QSB-Switch | 0.212 | 0.60 | 1% | **0.464** |
| QSB | 0.192 | 0.62 | 1% | 0.417 |
| AnchorAL, oracle start | 0.104 | 0.25 | 4% | 0.441 |
| Chung (random) | 0.021 | **0.80** | 0% | 0.308 |

A regression within each setting over 885 gold runs gives

```latex
F_1 \approx \alpha_{\text{setting}} + 0.081\,\ln(\text{positives found}) + 0.111\,\frac{n_{\text{eff}}}{B} \quad (R^2 = 0.45)
```

F1 rewards both finding positives and keeping the sample representative, so it peaks between random sampling (most spread) and SEALS (most positives). The fit predicts QSB's F1 lead over SEALS at +0.03, against +0.036 observed. In our data the method with the most positives per call and the method with the best F1 differ at every budget, which is the case for separate modes.

**Inside one method.** We re-ran QSB's sampler with one design value changed at a time (47 values, 8,460 runs). The share of random rows reproduces the trade-off: going from 15% to 0% raises positives per call by 0.023 and kinds by 0.022 with F1 unchanged, 30% raises gold-label F1 by 0.016 but costs 0.023 positives per call, and 100% (close to random sampling) loses on all three. Fewer clusters lose kinds (5 clusters: −0.052) and more lose positives (300: −0.039); seeding 2.5–20% of the budget performs alike. Choosing each value on seed 0 and testing on seeds 1–4, no value beats the defaults on F1, so the F1 mode keeps them; chosen for kinds, 5% random rows add 0.034 kinds (57–22, p = 1e-4), so the kinds mode uses it. With no random rows QSB comes within 0.002 of SEALS on positives per call but still loses the paired comparison (30–58).

## 7. Budgets and speed

| Gold labels, mean of 45 runs | 500 | 1,000 (held out) | 2,000 | 5,000 (held out) |
| --- | --- | --- | --- | --- |
| QSB-Switch F1 | **0.419** | **0.466** | **0.509** | **0.528** |
| Best other F1 | 0.419 | 0.452 | 0.503 | 0.522 |
| QSB-Switch / best other kinds | 0.65 / 0.65 | 0.82 / 0.82 | 0.90 / 0.90 | 0.96 / 0.97 |
| QSB-Switch / SEALS positives per call | 0.255 / 0.280 | 0.216 / 0.249 | 0.169 / 0.194 | 0.108 / 0.122 |
| Chung / LTS F1 | 0.25 / 0.18 | 0.30 / 0.28 | 0.36 / 0.32 | 0.40 / 0.44 |

More labels make every method better and narrow the gaps; at 5,000 labels LTS's F1 comes within 0.03 of QSB's, and QSB is still above both papers on all three values in 6 of 9 settings.

**Speed.** On an A100, QSB with an LR proxy takes 59 s per query against LTS's 196 s, or 13 s once the table's embeddings exist (15×); Chung takes 47 s. LTS's cost is BERT inside the loop (104 s) plus LDA (55 s). QSB-Switch adds one BERT fine-tune only when its rule selects it (59% of runs). Every method spends 266–289 tokens per label, but QSB needs 1,525 tokens per true positive found against 4,959 for LTS and 13,367 for Chung; SEALS needs 1,255.

## 8. Limitations

- **One open-weight labeler.** Qwen2.5-14B replaces Gemini and GPT-4 and over-calls toxicity; a stronger labeler may change the size of the gaps. Real Gemini calls were limited to 476.
- **Shark's pool labels are not human labels.** Shark's F1 is against experts, but its positives per call and kinds (3 of 9 settings) use the labels shipped with LTS.
- **Not the full published systems.** Smaller embeddings for everyone, and LR proxies for AnchorAL and SEALS; we compare samplers under identical conditions.
- **Human labels inside QSB-Switch.** Plain QSB needs none, but QSB-Switch's audit needs 100 rows with known labels per query and its BERT route uses a 500-row labelled set to stop training, as LTS assumes about 500 expert labels per task.
- **Selection on the test settings.** QSB-Switch's rule was chosen on seed 0 of the same settings, because the dev task (20 Newsgroups) cannot measure kinds; seeds 1–4 and two budgets are its clean test. The corrected labeler audit is offline only.
- **SEALS wins on positives per call** at every budget and under both label sources.
- **The design-value sweep** covers budgets 500 and 2,000 only.

## 9. Conclusion

For needle-in-a-haystack filters, the answer is yes at query-engine speed: with gold labels QSB beats Chung et al. and LTS on positives per call, kinds and F1 in 14 of 18 settings, and in every setting with at most 1% positives, while running 3.3× faster than LTS. No method maximises all three values, and the bounds and the fit explain why: exploiting known positives narrows the sample that the proxy learns from. QSB-Switch therefore puts F1 first and has the best gold-label F1 of 13 methods at every budget, with positives-per-call and kinds modes for other needs. The next step is to run the prevalence-corrected labeler audit for real, so that the method also holds up under an over-calling LLM.

The full report (23 pages: per-setting results, AnchorAL comparison, token costs, reproduction commands) accompanies this paper.

## References

1. Chung et al. 100x Cost & Latency Reduction: Performance Analysis of AI Query Approximation using Lightweight Proxy Models. SIGMOD 2026.
2. Barbosa et al. A Cost-Effective LLM-based Approach to Identify Wildlife Trafficking in Online Marketplaces. SIGMOD 2025.
3. Coleman et al. Similarity Search for Efficient Active Learning and Search of Rare Concepts (SEALS). AAAI 2022.
4. Lesci and Vlachos. AnchorAL: Computationally Efficient Active Learning for Large and Imbalanced Datasets. NAACL 2024.
5. Attenberg and Provost. Why Label When You Can Search? KDD 2010.
6. Chapelle and Li. An Empirical Evaluation of Thompson Sampling. NeurIPS 2011.
7. Kang et al. Approximate Selection with Guarantees using Proxies (SUPG). PVLDB 2020.
8. Patel et al. Semantic Operators and Their Optimization (LOTUS). PVLDB 18, 2025.
9. Cortes, Mansour and Mohri. Learning Bounds for Importance Weighting. NeurIPS 2010.
10. Gilardi, Alizadeh and Kubli. ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks. PNAS 2023.
