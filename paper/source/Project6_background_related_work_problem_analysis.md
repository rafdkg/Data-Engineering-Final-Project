# Finding Rare Positives at Query-Engine Speed

## Background

A semantic filter selects records based on meaning. For example, a query may ask whether a listing sells a real shark product or whether a comment contains a threat. An LLM can interpret the predicate and classify each row, but row-by-row inference scales with table size. A proxy approach spends a limited labeling budget on selected rows, trains a smaller classifier on those labels, and uses the classifier to score the table. This shifts the design question to which rows are worth labeling.

Rare predicates make uniform sampling unreliable. At 0.3% prevalence, a random sample of 500 rows contains only 1.5 positives in expectation and has roughly a 22% chance of containing none, assuming independent draws. Class weighting can increase the influence of positives that were sampled. The sampler still needs to find examples that show how the predicate manifests across the table.

## Related work

Chung et al. (SIGMOD 2026) use a lightweight proxy for semantic queries. They label a random sample with an LLM and fit logistic regression to row embeddings. This provides a fast baseline, especially when embeddings can be reused across queries. Its weakness under extreme imbalance is the initial random sample, which may contain too few positives to train a useful classifier.

Barbosa et al. (SIGMOD 2025) address rare positives in wildlife marketplace ads with Learn to Sample (LTS). Their method uses Thompson sampling to allocate labels across topic clusters and repeatedly fine-tunes a BERT classifier. LTS shows how adaptive sampling can concentrate labels on promising parts of the table. Repeated BERT training adds latency, motivating a lighter model inside the sampling loop.

SEALS uses nearest neighbors around labeled examples to restrict the candidate pool for active learning. AnchorAL also uses neighborhoods, selecting anchors to construct smaller candidate pools in imbalanced settings. These methods provide comparisons for testing whether a query-informed cluster sampler offers a better balance of discovery and coverage. The project reports its AnchorAL comparison with an oracle start, which matters when interpreting its performance as a practical cold-start baseline.

Our Query-Seeded Bandit (QSB) combines query information with adaptive cluster sampling and a lightweight logistic regression model inside the loop. Query information gives the sampler a starting point before it has observed labeled positives. Feedback from subsequent batches guides allocation, while some random sampling preserves exposure to other regions. QSB-Switch extends the design by offering modes for positive yield, coverage of positive kinds, or final proxy F1.

## Problem analysis

Under a fixed labeling budget, high yield, broad coverage, and good proxy performance can require sampling different rows. A sampler focused on a dense cluster may quickly find many true positives, yet repeatedly see the same type of match. Exploring other clusters can uncover more kinds of positives at the cost of spending labels in less productive regions. A proxy that must score the entire table also needs examples that help it distinguish positives from plausible negatives outside the most promising clusters. We therefore evaluate true positives per label, coverage of positive kinds, and held-out F1 against human labels as separate outcomes. Timing matters as well, particularly the distinction between computing table embeddings once and running another query with embeddings already available.

A second challenge is label noise. At low prevalence, false positives from the labeler can outnumber correctly labeled positives, even when the labeler appears precise on an evaluation sample enriched with positives. The project compares a gold-label simulation with Qwen-labeled runs and evaluates proxy quality against human labels in both cases. The switch's F1 mode averaged 0.464 F1 with gold training labels and 0.374 with Qwen training labels at the headline budgets of 500 and 2,000. With Qwen labels, using the same sampling setup and always choosing logistic regression yielded 0.396. This comparison identifies the proxy selection rule as a practical limitation. The proposed prevalence correction was assessed offline and still needs end-to-end validation.

## References

- Chung et al. (2026). [100x Cost & Latency Reduction: Performance Analysis of AI Query Approximation using Lightweight Proxy Models](https://doi.org/10.1145/3802002).
- Barbosa et al. (2025). [A Cost-Effective LLM-based Approach to Identify Wildlife Trafficking in Online Marketplaces](https://arxiv.org/abs/2504.21211).
- Coleman et al. (2022). [Similarity Search for Efficient Active Learning and Search of Rare Concepts](https://arxiv.org/abs/2007.00077).
- Lesci and Vlachos (2024). [AnchorAL: Computationally Efficient Active Learning for Large and Imbalanced Datasets](https://aclanthology.org/2024.naacl-long.467/).
- Project 6. [Short paper source](https://github.com/shuhancai183/Data-Engineering-Final-Project/blob/main/paper/source/report_short.md) and [repository results summary](https://github.com/shuhancai183/Data-Engineering-Final-Project).
