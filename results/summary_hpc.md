# A100 results: 5 seeds x 18 settings x budgets, conditions ['gold', 'llm']

## LLM labeler qwen2.5-14b on the A100 (model load 479s)

| task | rows | LLM positives | precision vs human | recall vs human | F1 vs human | tokens in | s/row (batched) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lts_shark | 14990 | 611 | 0.926 | 0.853 | 0.888 | 4,041,923 | nan |
| toxic_conv | 99583 | 21178 | 0.253 | 0.677 | 0.368 | 24,321,562 | nan |
| jigsaw_threat | 159571 | 2378 | 0.170 | 0.847 | 0.284 | 44,872,481 | 0.0129 |
| jigsaw_severe | 159571 | 17275 | 0.157 | 0.908 | 0.268 | 49,340,469 | 0.0126 |

## Condition: gold labels

|                             |   ppc_true |   ppc_llm_said |   kinds_coverage |   proxy_f1 |   proxy_precision |   proxy_recall |   proxy_accuracy |   proxy_ap |   t_embed_s |   t_prep_s |   t_loop_s |   t_final_train_s |   t_infer_table_s |   t_total_s |   t_per_query_reused_emb_s |   llm_tokens |   llm_s_batched |   llm_tokens_per_true_pos |   llm_tokens_per_true_pos_median_run |
|:----------------------------|-----------:|---------------:|-----------------:|-----------:|------------------:|---------------:|-----------------:|-----------:|------------:|-----------:|-----------:|------------------:|------------------:|------------:|---------------------------:|-------------:|----------------:|--------------------------:|-------------------------------------:|
| Chung (random+LR)           |      0.021 |          0.021 |            0.447 |      0.308 |             0.343 |          0.363 |            0.928 |      0.36  |      46.449 |      0     |      0.033 |             0.182 |             0.011 |      46.676 |                      0.226 |       342785 |          15.856 |                  13366.8  |                             30903.9  |
| LTS (BERT)                  |      0.051 |          0.051 |            0.49  |      0.252 |             0.278 |          0.28  |            0.939 |      0.29  |       0     |     55.238 |    104.303 |             0     |            36.494 |     196.035 |                    196.035 |       340610 |          15.856 |                   4958.74 |                             23707.1  |
| SEALS (LR)                  |      0.237 |          0.237 |            0.744 |      0.381 |             0.535 |          0.321 |            0.954 |      0.432 |      46.449 |      0     |      3.103 |             0.007 |             0.003 |      49.563 |                      3.113 |       330910 |          15.856 |                   1254.98 |                              2345.01 |
| Keywords, Qwen-written (LR) |      0.036 |          0.036 |            0.467 |      0.211 |             0.2   |          0.364 |            0.898 |      0.271 |      46.449 |      0     |      2.2   |             0.006 |             0.003 |      48.659 |                      2.21  |       347139 |          15.856 |                   9657.66 |                             16951.4  |
| AnchorAL-LR (query start)   |      0.098 |          0.098 |            0.652 |      0.404 |             0.438 |          0.424 |            0.944 |      0.427 |      46.449 |      2.001 |      3.09  |             0.007 |             0.003 |      51.551 |                      5.102 |       336200 |          15.856 |                   2841.39 |                              3846.5  |
| AnchorAL-LR (oracle start)  |      0.104 |          0.104 |            0.726 |      0.441 |             0.479 |          0.431 |            0.955 |      0.453 |      46.449 |      0     |      3.162 |             0.008 |             0.003 |      49.622 |                      3.173 |       336977 |          15.856 |                   2641.12 |                              3001.94 |
| QSB (LR)                    |      0.192 |          0.192 |            0.752 |      0.417 |             0.53  |          0.373 |            0.958 |      0.456 |      46.449 |      2.238 |     10.558 |             0.24  |             0.013 |      59.498 |                     13.049 |       332209 |          15.856 |                   1524.59 |                              3097.88 |
| QSB+BERT                    |      0.192 |          0.192 |            0.752 |      0.442 |             0.456 |          0.511 |            0.954 |      0.465 |      46.449 |      2.238 |     10.558 |            21.029 |            36.532 |     116.807 |                     70.357 |       332209 |          15.856 |                   1524.59 |                              3097.88 |
| QSB-Auto (LR)               |      0.153 |          0.153 |            0.744 |      0.425 |             0.506 |          0.39  |            0.956 |      0.455 |      46.449 |      2.238 |     10.043 |             0.232 |             0.013 |      58.975 |                     12.526 |       333275 |          15.856 |                   1891.94 |                              3097.88 |
| QSB-Auto (hybrid)           |      0.153 |          0.153 |            0.744 |      0.447 |             0.503 |          0.431 |            0.958 |      0.473 |      46.449 |      2.238 |      9.951 |             3.954 |             5.098 |      67.691 |                     21.241 |       333275 |          15.856 |                   1891.94 |                              3097.88 |
| QSB-Anchor (LR)             |      0.177 |          0.177 |            0.755 |      0.427 |             0.522 |          0.395 |            0.958 |      0.462 |      46.449 |      2.079 |      3.043 |             0.008 |             0.004 |      51.582 |                      5.133 |       331749 |          15.856 |                   1598.1  |                              3885.36 |
| QSB, synthetic seeds (LR)   |      0.212 |          0.212 |            0.778 |      0.417 |             0.545 |          0.369 |            0.956 |      0.46  |      46.449 |      2.056 |      1.289 |             0.007 |             0.003 |      49.805 |                      3.356 |       330558 |          15.856 |                   1420.19 |                              2731.81 |
| QSB-Switch (F1 mode)        |      0.212 |          0.212 |            0.778 |      0.464 |             0.513 |          0.478 |            0.955 |      0.492 |      46.449 |      2.178 |     10.819 |            17.968 |            21.522 |      98.937 |                     52.487 |       330560 |          15.856 |                   1420.2  |                              2731.81 |

- QSB (LR) beats BOTH papers on all three values in 14/18 settings; not in: lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- QSB+BERT beats BOTH papers on all three values in 13/18 settings; not in: jigsaw_severe|natural|500, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|0.005|500, toxic_conv|natural|2000
- QSB-Auto (LR) beats BOTH papers on all three values in 14/18 settings; not in: lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- QSB-Auto (hybrid) beats BOTH papers on all three values in 15/18 settings; not in: lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000
- QSB-Anchor (LR) beats BOTH papers on all three values in 14/18 settings; not in: lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- QSB, synthetic seeds (LR) beats BOTH papers on all three values in 15/18 settings; not in: lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- QSB-Switch (F1 mode) beats BOTH papers on all three values in 15/18 settings; not in: jigsaw_severe|natural|500, lts_shark|natural|500, toxic_conv|natural|2000
- AnchorAL-LR (query start) beats BOTH papers on all three values in 14/18 settings; not in: lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- AnchorAL-LR (oracle start) beats BOTH papers on all three values in 14/18 settings; not in: lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- SEALS (LR) beats BOTH papers on all three values in 12/18 settings; not in: jigsaw_severe|natural|500, lts_shark|0.01|500, lts_shark|natural|500, toxic_conv|0.005|500, toxic_conv|natural|2000, toxic_conv|natural|500
- Keywords, Qwen-written (LR) beats BOTH papers on all three values in 7/18 settings; not in: jigsaw_severe|0.005|2000, jigsaw_severe|natural|2000, jigsaw_severe|natural|500, lts_shark|0.005|2000, lts_shark|0.005|500, lts_shark|0.01|2000, lts_shark|0.01|500, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|0.005|2000, toxic_conv|natural|2000

Paired sign tests over (setting, seed) runs:
- QSB (LR) vs Chung (random+LR): ppc_true 88-1 (p=2.9e-25, mean +0.171); kinds_coverage 72-9 (p=2.5e-13, mean +0.305); proxy_f1 66-21 (p=1.4e-06, mean +0.109)
- QSB (LR) vs LTS (BERT): ppc_true 88-2 (p=6.6e-24, mean +0.141); kinds_coverage 70-12 (p=4.1e-11, mean +0.262); proxy_f1 71-14 (p=2.4e-10, mean +0.165)
- QSB+BERT vs Chung (random+LR): ppc_true 88-1 (p=2.9e-25, mean +0.171); kinds_coverage 72-9 (p=2.5e-13, mean +0.305); proxy_f1 73-12 (p=8.1e-12, mean +0.135)
- QSB+BERT vs LTS (BERT): ppc_true 88-2 (p=6.6e-24, mean +0.141); kinds_coverage 70-12 (p=4.1e-11, mean +0.262); proxy_f1 74-7 (p=3.2e-15, mean +0.190)
- QSB-Auto (LR) vs Chung (random+LR): ppc_true 88-1 (p=2.9e-25, mean +0.132); kinds_coverage 71-9 (p=4.4e-13, mean +0.297); proxy_f1 74-13 (p=1.6e-11, mean +0.118)
- QSB-Auto (LR) vs LTS (BERT): ppc_true 85-5 (p=7.5e-20, mean +0.102); kinds_coverage 70-12 (p=4.1e-11, mean +0.254); proxy_f1 70-15 (p=1.2e-09, mean +0.173)
- QSB-Auto (hybrid) vs Chung (random+LR): ppc_true 88-1 (p=2.9e-25, mean +0.132); kinds_coverage 71-9 (p=4.4e-13, mean +0.297); proxy_f1 81-6 (p=7.0e-18, mean +0.140)
- QSB-Auto (hybrid) vs LTS (BERT): ppc_true 85-5 (p=7.5e-20, mean +0.102); kinds_coverage 70-12 (p=4.1e-11, mean +0.254); proxy_f1 78-7 (p=2.8e-16, mean +0.196)
- QSB-Anchor (LR) vs Chung (random+LR): ppc_true 88-1 (p=2.9e-25, mean +0.156); kinds_coverage 70-7 (p=3.5e-14, mean +0.308); proxy_f1 70-18 (p=2.1e-08, mean +0.120)
- QSB-Anchor (LR) vs LTS (BERT): ppc_true 87-2 (p=1.3e-23, mean +0.126); kinds_coverage 67-9 (p=4.3e-12, mean +0.265); proxy_f1 74-11 (p=1.3e-12, mean +0.176)
- QSB, synthetic seeds (LR) vs Chung (random+LR): ppc_true 89-1 (p=1.5e-25, mean +0.191); kinds_coverage 74-7 (p=3.2e-15, mean +0.331); proxy_f1 69-20 (p=1.8e-07, mean +0.109)
- QSB, synthetic seeds (LR) vs LTS (BERT): ppc_true 89-1 (p=1.5e-25, mean +0.161); kinds_coverage 72-9 (p=2.5e-13, mean +0.288); proxy_f1 75-13 (p=9.3e-12, mean +0.165)
- QSB-Switch (F1 mode) vs Chung (random+LR): ppc_true 89-1 (p=1.5e-25, mean +0.191); kinds_coverage 74-7 (p=3.2e-15, mean +0.331); proxy_f1 80-8 (p=4.6e-16, mean +0.157)
- QSB-Switch (F1 mode) vs LTS (BERT): ppc_true 89-1 (p=1.5e-25, mean +0.161); kinds_coverage 72-9 (p=2.5e-13, mean +0.288); proxy_f1 79-8 (p=8.4e-16, mean +0.212)

Head to head with AnchorAL (Lesci & Vlachos 2024), SEALS and keyword sampling, paired over (setting, seed):
- QSB (LR) vs AnchorAL-LR (query start): ppc_true 66-22 (p=2.9e-06, mean +0.094); kinds_coverage 55-15 (p=1.7e-06, mean +0.100); proxy_f1 43-44 (p=1.0e+00, mean +0.013)
- QSB (LR) vs AnchorAL-LR (oracle start): ppc_true 60-29 (p=1.3e-03, mean +0.088); kinds_coverage 44-27 (p=5.7e-02, mean +0.026); proxy_f1 31-55 (p=1.3e-02, mean -0.024)
- QSB (LR) vs SEALS (LR): ppc_true 15-72 (p=4.3e-10, mean -0.045); kinds_coverage 26-39 (p=1.4e-01, mean +0.008); proxy_f1 56-30 (p=6.7e-03, mean +0.036)
- QSB (LR) vs Keywords, Qwen-written (LR): ppc_true 83-5 (p=2.7e-19, mean +0.156); kinds_coverage 73-9 (p=1.4e-13, mean +0.284); proxy_f1 69-20 (p=1.8e-07, mean +0.206)
- QSB+BERT vs AnchorAL-LR (query start): ppc_true 66-22 (p=2.9e-06, mean +0.094); kinds_coverage 55-15 (p=1.7e-06, mean +0.100); proxy_f1 57-28 (p=2.2e-03, mean +0.038)
- QSB+BERT vs AnchorAL-LR (oracle start): ppc_true 60-29 (p=1.3e-03, mean +0.088); kinds_coverage 44-27 (p=5.7e-02, mean +0.026); proxy_f1 42-44 (p=9.1e-01, mean +0.001)
- QSB+BERT vs SEALS (LR): ppc_true 15-72 (p=4.3e-10, mean -0.045); kinds_coverage 26-39 (p=1.4e-01, mean +0.008); proxy_f1 58-26 (p=6.3e-04, mean +0.061)
- QSB+BERT vs Keywords, Qwen-written (LR): ppc_true 83-5 (p=2.7e-19, mean +0.156); kinds_coverage 73-9 (p=1.4e-13, mean +0.284); proxy_f1 69-19 (p=7.8e-08, mean +0.231)
- QSB-Auto (LR) vs AnchorAL-LR (query start): ppc_true 63-25 (p=6.3e-05, mean +0.055); kinds_coverage 52-17 (p=2.9e-05, mean +0.092); proxy_f1 44-43 (p=1.0e+00, mean +0.021)
- QSB-Auto (LR) vs AnchorAL-LR (oracle start): ppc_true 60-29 (p=1.3e-03, mean +0.049); kinds_coverage 41-30 (p=2.4e-01, mean +0.018); proxy_f1 30-56 (p=6.7e-03, mean -0.016)
- QSB-Auto (LR) vs SEALS (LR): ppc_true 15-72 (p=4.3e-10, mean -0.084); kinds_coverage 26-41 (p=8.6e-02, mean +0.000); proxy_f1 57-29 (p=3.4e-03, mean +0.044)
- QSB-Auto (LR) vs Keywords, Qwen-written (LR): ppc_true 83-5 (p=2.7e-19, mean +0.117); kinds_coverage 72-10 (p=1.0e-12, mean +0.277); proxy_f1 76-13 (p=5.4e-12, mean +0.214)
- QSB-Auto (hybrid) vs AnchorAL-LR (query start): ppc_true 63-25 (p=6.3e-05, mean +0.055); kinds_coverage 52-17 (p=2.9e-05, mean +0.092); proxy_f1 56-31 (p=9.7e-03, mean +0.043)
- QSB-Auto (hybrid) vs AnchorAL-LR (oracle start): ppc_true 60-29 (p=1.3e-03, mean +0.049); kinds_coverage 41-30 (p=2.4e-01, mean +0.018); proxy_f1 43-43 (p=1.0e+00, mean +0.006)
- QSB-Auto (hybrid) vs SEALS (LR): ppc_true 15-72 (p=4.3e-10, mean -0.084); kinds_coverage 26-41 (p=8.6e-02, mean +0.000); proxy_f1 62-24 (p=5.1e-05, mean +0.066)
- QSB-Auto (hybrid) vs Keywords, Qwen-written (LR): ppc_true 83-5 (p=2.7e-19, mean +0.117); kinds_coverage 72-10 (p=1.0e-12, mean +0.277); proxy_f1 78-11 (p=1.4e-13, mean +0.236)
- QSB-Anchor (LR) vs AnchorAL-LR (query start): ppc_true 61-25 (p=1.3e-04, mean +0.079); kinds_coverage 54-14 (p=1.1e-06, mean +0.103); proxy_f1 46-40 (p=5.9e-01, mean +0.023)
- QSB-Anchor (LR) vs AnchorAL-LR (oracle start): ppc_true 56-32 (p=1.4e-02, mean +0.073); kinds_coverage 46-25 (p=1.7e-02, mean +0.029); proxy_f1 37-50 (p=2.0e-01, mean -0.014)
- QSB-Anchor (LR) vs SEALS (LR): ppc_true 16-71 (p=2.0e-09, mean -0.060); kinds_coverage 23-38 (p=7.2e-02, mean +0.011); proxy_f1 59-26 (p=4.5e-04, mean +0.046)
- QSB-Anchor (LR) vs Keywords, Qwen-written (LR): ppc_true 87-3 (p=2.0e-22, mean +0.141); kinds_coverage 73-10 (p=5.8e-13, mean +0.288); proxy_f1 74-15 (p=1.5e-10, mean +0.216)
- QSB, synthetic seeds (LR) vs AnchorAL-LR (query start): ppc_true 74-16 (p=4.4e-10, mean +0.114); kinds_coverage 60-10 (p=8.0e-10, mean +0.126); proxy_f1 51-36 (p=1.3e-01, mean +0.012)
- QSB, synthetic seeds (LR) vs AnchorAL-LR (oracle start): ppc_true 68-22 (p=1.2e-06, mean +0.108); kinds_coverage 45-23 (p=1.0e-02, mean +0.052); proxy_f1 37-51 (p=1.7e-01, mean -0.025)
- QSB, synthetic seeds (LR) vs SEALS (LR): ppc_true 16-70 (p=3.2e-09, mean -0.025); kinds_coverage 29-32 (p=8.0e-01, mean +0.034); proxy_f1 64-24 (p=2.4e-05, mean +0.036)
- QSB, synthetic seeds (LR) vs Keywords, Qwen-written (LR): ppc_true 89-1 (p=1.5e-25, mean +0.176); kinds_coverage 76-6 (p=1.6e-16, mean +0.311); proxy_f1 73-17 (p=1.9e-09, mean +0.205)
- QSB-Switch (F1 mode) vs AnchorAL-LR (query start): ppc_true 74-16 (p=4.4e-10, mean +0.114); kinds_coverage 60-10 (p=8.0e-10, mean +0.126); proxy_f1 67-21 (p=9.2e-07, mean +0.060)
- QSB-Switch (F1 mode) vs AnchorAL-LR (oracle start): ppc_true 68-22 (p=1.2e-06, mean +0.108); kinds_coverage 45-23 (p=1.0e-02, mean +0.052); proxy_f1 54-34 (p=4.2e-02, mean +0.023)
- QSB-Switch (F1 mode) vs SEALS (LR): ppc_true 16-70 (p=3.2e-09, mean -0.025); kinds_coverage 29-32 (p=8.0e-01, mean +0.034); proxy_f1 69-19 (p=7.8e-08, mean +0.083)
- QSB-Switch (F1 mode) vs Keywords, Qwen-written (LR): ppc_true 89-1 (p=1.5e-25, mean +0.176); kinds_coverage 76-6 (p=1.6e-16, mean +0.311); proxy_f1 82-8 (p=1.4e-16, mean +0.253)
- QSB (LR) above AnchorAL-LR (query start) on all three values in 6/18 settings
- QSB (LR) above AnchorAL-LR (oracle start) on all three values in 2/18 settings
- QSB (LR) above SEALS (LR) on all three values in 3/18 settings
- QSB (LR) above Keywords, Qwen-written (LR) on all three values in 15/18 settings
- QSB+BERT above AnchorAL-LR (query start) on all three values in 9/18 settings
- QSB+BERT above AnchorAL-LR (oracle start) on all three values in 5/18 settings
- QSB+BERT above SEALS (LR) on all three values in 2/18 settings
- QSB+BERT above Keywords, Qwen-written (LR) on all three values in 12/18 settings
- QSB-Auto (LR) above AnchorAL-LR (query start) on all three values in 6/18 settings
- QSB-Auto (LR) above AnchorAL-LR (oracle start) on all three values in 2/18 settings
- QSB-Auto (LR) above SEALS (LR) on all three values in 3/18 settings
- QSB-Auto (LR) above Keywords, Qwen-written (LR) on all three values in 14/18 settings
- QSB-Auto (hybrid) above AnchorAL-LR (query start) on all three values in 9/18 settings
- QSB-Auto (hybrid) above AnchorAL-LR (oracle start) on all three values in 5/18 settings
- QSB-Auto (hybrid) above SEALS (LR) on all three values in 3/18 settings
- QSB-Auto (hybrid) above Keywords, Qwen-written (LR) on all three values in 14/18 settings
- QSB-Anchor (LR) above AnchorAL-LR (query start) on all three values in 9/18 settings
- QSB-Anchor (LR) above AnchorAL-LR (oracle start) on all three values in 4/18 settings
- QSB-Anchor (LR) above SEALS (LR) on all three values in 2/18 settings
- QSB-Anchor (LR) above Keywords, Qwen-written (LR) on all three values in 14/18 settings
- QSB, synthetic seeds (LR) above AnchorAL-LR (query start) on all three values in 9/18 settings
- QSB, synthetic seeds (LR) above AnchorAL-LR (oracle start) on all three values in 4/18 settings
- QSB, synthetic seeds (LR) above SEALS (LR) on all three values in 4/18 settings
- QSB, synthetic seeds (LR) above Keywords, Qwen-written (LR) on all three values in 16/18 settings
- QSB-Switch (F1 mode) above AnchorAL-LR (query start) on all three values in 12/18 settings
- QSB-Switch (F1 mode) above AnchorAL-LR (oracle start) on all three values in 7/18 settings
- QSB-Switch (F1 mode) above SEALS (LR) on all three values in 4/18 settings
- QSB-Switch (F1 mode) above Keywords, Qwen-written (LR) on all three values in 16/18 settings

QSB-Anchor (LR) vs plain QSB, paired over (setting, seed):
- QSB-Anchor (LR) vs QSB (LR): ppc_true 39-47 (p=4.5e-01, mean -0.015); kinds_coverage 29-24 (p=5.8e-01, mean +0.003); proxy_f1 50-36 (p=1.6e-01, mean +0.010)

QSB, synthetic seeds (LR) vs plain QSB, paired over (setting, seed):
- QSB, synthetic seeds (LR) vs QSB (LR): ppc_true 64-19 (p=7.4e-07, mean +0.020); kinds_coverage 31-25 (p=5.0e-01, mean +0.026); proxy_f1 42-43 (p=1.0e+00, mean -0.000)

QSB-Switch (F1 mode) vs plain QSB, paired over (setting, seed):
- QSB-Switch (F1 mode) vs QSB (LR): ppc_true 64-19 (p=7.4e-07, mean +0.020); kinds_coverage 31-25 (p=5.0e-01, mean +0.026); proxy_f1 65-23 (p=8.5e-06, mean +0.047)

## Condition: real LLM labels (qwen2.5-14b)

|                             |   ppc_true |   ppc_llm_said |   kinds_coverage |   proxy_f1 |   proxy_precision |   proxy_recall |   proxy_accuracy |   proxy_ap |   t_embed_s |   t_prep_s |   t_loop_s |   t_final_train_s |   t_infer_table_s |   t_total_s |   t_per_query_reused_emb_s |   llm_tokens |   llm_s_batched |   llm_tokens_per_true_pos |   llm_tokens_per_true_pos_median_run |
|:----------------------------|-----------:|---------------:|-----------------:|-----------:|------------------:|---------------:|-----------------:|-----------:|------------:|-----------:|-----------:|------------------:|------------------:|------------:|---------------------------:|-------------:|----------------:|--------------------------:|-------------------------------------:|
| Chung (random+LR)           |      0.021 |          0.094 |            0.447 |      0.275 |             0.279 |          0.691 |            0.815 |      0.35  |      46.449 |      0     |      0.034 |             0.195 |             0.012 |      46.69  |                      0.241 |       342785 |          15.856 |                  13366.8  |                             30903.9  |
| LTS (BERT)                  |      0.05  |          0.183 |            0.566 |      0.26  |             0.273 |          0.448 |            0.909 |      0.299 |       0     |     55.013 |     81.109 |             0     |            36.367 |     172.489 |                    172.489 |       339807 |          15.856 |                   5157.27 |                             14816.7  |
| SEALS (LR)                  |      0.217 |          0.53  |            0.764 |      0.395 |             0.465 |          0.421 |            0.949 |      0.432 |      46.449 |      0     |      3.166 |             0.008 |             0.004 |      49.627 |                      3.178 |       336916 |          15.856 |                   1447.1  |                              2501.53 |
| Keywords, Qwen-written (LR) |      0.036 |          0.141 |            0.467 |      0.143 |             0.178 |          0.578 |            0.795 |      0.252 |      46.449 |      0     |      2.193 |             0.007 |             0.004 |      48.653 |                      2.204 |       347139 |          15.856 |                   9657.66 |                             16951.4  |
| AnchorAL-LR (query start)   |      0.056 |          0.239 |            0.481 |      0.345 |             0.348 |          0.629 |            0.892 |      0.392 |      46.449 |      2.122 |      3.352 |             0.008 |             0.004 |      51.935 |                      5.486 |       362004 |          15.856 |                   6124.13 |                             13053.1  |
| AnchorAL-LR (oracle start)  |      0.051 |          0.205 |            0.561 |      0.351 |             0.354 |          0.673 |            0.879 |      0.409 |      46.449 |      0     |      3.314 |             0.008 |             0.004 |      49.775 |                      3.326 |       360138 |          15.856 |                   6272.97 |                             10861.4  |
| QSB (LR)                    |      0.166 |          0.444 |            0.737 |      0.392 |             0.416 |          0.489 |            0.943 |      0.432 |      46.449 |      2.269 |     11.239 |             0.229 |             0.013 |      60.199 |                     13.75  |       340898 |          15.856 |                   1868.5  |                              3046.93 |
| QSB+BERT                    |      0.166 |          0.444 |            0.737 |      0.366 |             0.363 |          0.641 |            0.913 |      0.424 |      46.449 |      2.269 |     11.239 |            23.073 |            36.484 |     119.516 |                     73.066 |       340898 |          15.856 |                   1868.5  |                              3046.93 |
| QSB-Auto (LR)               |      0.112 |          0.296 |            0.669 |      0.37  |             0.377 |          0.582 |            0.913 |      0.418 |      46.449 |      2.269 |      9.761 |             0.218 |             0.014 |      58.711 |                     12.262 |       342249 |          15.856 |                   2903.7  |                              4276.28 |
| QSB-Auto (hybrid)           |      0.112 |          0.296 |            0.669 |      0.385 |             0.375 |          0.604 |            0.923 |      0.429 |      46.449 |      2.269 |      9.82  |            14.869 |            29.431 |     102.839 |                     56.389 |       342249 |          15.856 |                   2903.7  |                              4276.28 |
| QSB-Anchor (LR)             |      0.149 |          0.41  |            0.718 |      0.387 |             0.408 |          0.519 |            0.938 |      0.431 |      46.449 |      2.14  |      3.951 |             0.007 |             0.004 |      52.552 |                      6.102 |       343337 |          15.856 |                   2062.09 |                              3389.21 |
| QSB, synthetic seeds (LR)   |      0.185 |          0.461 |            0.747 |      0.396 |             0.422 |          0.488 |            0.944 |      0.436 |      46.449 |      2.128 |      2.122 |             0.007 |             0.003 |      50.71  |                      4.26  |       335662 |          15.856 |                   1681.11 |                              2984.97 |
| QSB-Switch (F1 mode)        |      0.185 |          0.461 |            0.748 |      0.374 |             0.389 |          0.587 |            0.929 |      0.433 |      46.449 |      2.145 |     10.864 |            16.73  |            22.129 |      98.317 |                     51.868 |       335684 |          15.856 |                   1680.66 |                              2984.97 |

- QSB (LR) beats BOTH papers on all three values in 12/18 settings; not in: jigsaw_severe|natural|2000, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|0.01|2000, toxic_conv|natural|2000, toxic_conv|natural|500
- QSB+BERT beats BOTH papers on all three values in 10/18 settings; not in: jigsaw_severe|0.005|2000, jigsaw_severe|0.005|500, jigsaw_severe|natural|2000, jigsaw_severe|natural|500, lts_shark|natural|2000, toxic_conv|0.01|2000, toxic_conv|natural|2000, toxic_conv|natural|500
- QSB-Auto (LR) beats BOTH papers on all three values in 9/18 settings; not in: jigsaw_severe|0.005|2000, jigsaw_severe|0.005|500, jigsaw_severe|natural|2000, jigsaw_severe|natural|500, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|0.005|2000, toxic_conv|0.01|2000, toxic_conv|natural|2000
- QSB-Auto (hybrid) beats BOTH papers on all three values in 9/18 settings; not in: jigsaw_severe|0.005|2000, jigsaw_severe|0.005|500, jigsaw_severe|natural|2000, jigsaw_severe|natural|500, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|0.005|2000, toxic_conv|0.01|2000, toxic_conv|natural|2000
- QSB-Anchor (LR) beats BOTH papers on all three values in 13/18 settings; not in: jigsaw_severe|natural|2000, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- QSB, synthetic seeds (LR) beats BOTH papers on all three values in 13/18 settings; not in: jigsaw_severe|natural|2000, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- QSB-Switch (F1 mode) beats BOTH papers on all three values in 11/18 settings; not in: jigsaw_severe|0.005|500, jigsaw_severe|natural|2000, jigsaw_severe|natural|500, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- AnchorAL-LR (query start) beats BOTH papers on all three values in 7/18 settings; not in: jigsaw_severe|0.005|2000, jigsaw_severe|0.005|500, jigsaw_severe|natural|2000, jigsaw_severe|natural|500, lts_shark|0.005|2000, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|0.005|2000, toxic_conv|0.01|2000, toxic_conv|natural|2000, toxic_conv|natural|500
- AnchorAL-LR (oracle start) beats BOTH papers on all three values in 8/18 settings; not in: jigsaw_severe|0.005|2000, jigsaw_severe|0.005|500, jigsaw_severe|natural|2000, jigsaw_severe|natural|500, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|0.005|2000, toxic_conv|0.01|2000, toxic_conv|natural|2000, toxic_conv|natural|500
- SEALS (LR) beats BOTH papers on all three values in 13/18 settings; not in: jigsaw_severe|natural|2000, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|natural|2000, toxic_conv|natural|500
- Keywords, Qwen-written (LR) beats BOTH papers on all three values in 3/18 settings; not in: jigsaw_severe|0.005|2000, jigsaw_severe|0.005|500, jigsaw_severe|natural|2000, jigsaw_severe|natural|500, jigsaw_threat|natural|2000, jigsaw_threat|natural|500, lts_shark|0.005|2000, lts_shark|0.005|500, lts_shark|0.01|2000, lts_shark|0.01|500, lts_shark|natural|2000, lts_shark|natural|500, toxic_conv|0.005|2000, toxic_conv|0.01|2000, toxic_conv|natural|2000

Paired sign tests over (setting, seed) runs:
- QSB (LR) vs Chung (random+LR): ppc_true 89-0 (p=3.2e-27, mean +0.145); kinds_coverage 73-7 (p=5.8e-15, mean +0.290); proxy_f1 75-15 (p=9.2e-11, mean +0.117)
- QSB (LR) vs LTS (BERT): ppc_true 88-1 (p=2.9e-25, mean +0.116); kinds_coverage 56-20 (p=4.4e-05, mean +0.171); proxy_f1 73-17 (p=1.9e-09, mean +0.131)
- QSB+BERT vs Chung (random+LR): ppc_true 89-0 (p=3.2e-27, mean +0.145); kinds_coverage 73-7 (p=5.8e-15, mean +0.290); proxy_f1 83-7 (p=1.3e-17, mean +0.091)
- QSB+BERT vs LTS (BERT): ppc_true 88-1 (p=2.9e-25, mean +0.116); kinds_coverage 56-20 (p=4.4e-05, mean +0.171); proxy_f1 63-27 (p=1.9e-04, mean +0.106)
- QSB-Auto (LR) vs Chung (random+LR): ppc_true 88-2 (p=6.6e-24, mean +0.091); kinds_coverage 64-9 (p=2.4e-11, mean +0.222); proxy_f1 79-11 (p=7.8e-14, mean +0.095)
- QSB-Auto (LR) vs LTS (BERT): ppc_true 79-9 (p=4.2e-15, mean +0.062); kinds_coverage 46-29 (p=6.4e-02, mean +0.103); proxy_f1 54-36 (p=7.3e-02, mean +0.110)
- QSB-Auto (hybrid) vs Chung (random+LR): ppc_true 88-2 (p=6.6e-24, mean +0.091); kinds_coverage 64-9 (p=2.4e-11, mean +0.222); proxy_f1 78-12 (p=5.2e-13, mean +0.110)
- QSB-Auto (hybrid) vs LTS (BERT): ppc_true 79-9 (p=4.2e-15, mean +0.062); kinds_coverage 46-29 (p=6.4e-02, mean +0.103); proxy_f1 64-26 (p=7.7e-05, mean +0.125)
- QSB-Anchor (LR) vs Chung (random+LR): ppc_true 90-0 (p=1.6e-27, mean +0.128); kinds_coverage 76-6 (p=1.6e-16, mean +0.272); proxy_f1 77-13 (p=3.2e-12, mean +0.112)
- QSB-Anchor (LR) vs LTS (BERT): ppc_true 88-2 (p=6.6e-24, mean +0.099); kinds_coverage 57-18 (p=7.2e-06, mean +0.152); proxy_f1 73-17 (p=1.9e-09, mean +0.127)
- QSB, synthetic seeds (LR) vs Chung (random+LR): ppc_true 89-0 (p=3.2e-27, mean +0.164); kinds_coverage 71-11 (p=6.8e-12, mean +0.300); proxy_f1 77-13 (p=3.2e-12, mean +0.121)
- QSB, synthetic seeds (LR) vs LTS (BERT): ppc_true 89-0 (p=3.2e-27, mean +0.136); kinds_coverage 55-16 (p=3.8e-06, mean +0.181); proxy_f1 77-13 (p=3.2e-12, mean +0.135)
- QSB-Switch (F1 mode) vs Chung (random+LR): ppc_true 89-0 (p=3.2e-27, mean +0.165); kinds_coverage 71-11 (p=6.8e-12, mean +0.301); proxy_f1 80-10 (p=1.1e-14, mean +0.099)
- QSB-Switch (F1 mode) vs LTS (BERT): ppc_true 89-0 (p=3.2e-27, mean +0.136); kinds_coverage 55-16 (p=3.8e-06, mean +0.182); proxy_f1 67-23 (p=3.8e-06, mean +0.114)

Head to head with AnchorAL (Lesci & Vlachos 2024), SEALS and keyword sampling, paired over (setting, seed):
- QSB (LR) vs AnchorAL-LR (query start): ppc_true 87-2 (p=1.3e-23, mean +0.110); kinds_coverage 76-6 (p=1.6e-16, mean +0.256); proxy_f1 72-18 (p=8.1e-09, mean +0.047)
- QSB (LR) vs AnchorAL-LR (oracle start): ppc_true 85-5 (p=7.5e-20, mean +0.115); kinds_coverage 70-8 (p=1.7e-13, mean +0.176); proxy_f1 72-18 (p=8.1e-09, mean +0.041)
- QSB (LR) vs SEALS (LR): ppc_true 6-81 (p=7.0e-18, mean -0.051); kinds_coverage 24-39 (p=7.7e-02, mean -0.028); proxy_f1 42-47 (p=6.7e-01, mean -0.004)
- QSB (LR) vs Keywords, Qwen-written (LR): ppc_true 88-1 (p=2.9e-25, mean +0.130); kinds_coverage 69-9 (p=1.4e-12, mean +0.269); proxy_f1 82-8 (p=1.4e-16, mean +0.248)
- QSB+BERT vs AnchorAL-LR (query start): ppc_true 87-2 (p=1.3e-23, mean +0.110); kinds_coverage 76-6 (p=1.6e-16, mean +0.256); proxy_f1 61-29 (p=9.7e-04, mean +0.021)
- QSB+BERT vs AnchorAL-LR (oracle start): ppc_true 85-5 (p=7.5e-20, mean +0.115); kinds_coverage 70-8 (p=1.7e-13, mean +0.176); proxy_f1 67-23 (p=3.8e-06, mean +0.016)
- QSB+BERT vs SEALS (LR): ppc_true 6-81 (p=7.0e-18, mean -0.051); kinds_coverage 24-39 (p=7.7e-02, mean -0.028); proxy_f1 31-59 (p=4.2e-03, mean -0.029)
- QSB+BERT vs Keywords, Qwen-written (LR): ppc_true 88-1 (p=2.9e-25, mean +0.130); kinds_coverage 69-9 (p=1.4e-12, mean +0.269); proxy_f1 88-2 (p=6.6e-24, mean +0.223)
- QSB-Auto (LR) vs AnchorAL-LR (query start): ppc_true 81-7 (p=4.5e-17, mean +0.056); kinds_coverage 67-13 (p=6.4e-10, mean +0.188); proxy_f1 72-18 (p=8.1e-09, mean +0.025)
- QSB-Auto (LR) vs AnchorAL-LR (oracle start): ppc_true 78-10 (p=3.3e-14, mean +0.061); kinds_coverage 64-15 (p=2.3e-08, mean +0.108); proxy_f1 77-13 (p=3.2e-12, mean +0.020)
- QSB-Auto (LR) vs SEALS (LR): ppc_true 5-81 (p=9.6e-19, mean -0.105); kinds_coverage 16-54 (p=5.9e-06, mean -0.096); proxy_f1 33-57 (p=1.5e-02, mean -0.025)
- QSB-Auto (LR) vs Keywords, Qwen-written (LR): ppc_true 81-7 (p=4.5e-17, mean +0.076); kinds_coverage 60-20 (p=8.6e-06, mean +0.202); proxy_f1 86-4 (p=4.3e-21, mean +0.227)
- QSB-Auto (hybrid) vs AnchorAL-LR (query start): ppc_true 81-7 (p=4.5e-17, mean +0.056); kinds_coverage 67-13 (p=6.4e-10, mean +0.188); proxy_f1 73-17 (p=1.9e-09, mean +0.040)
- QSB-Auto (hybrid) vs AnchorAL-LR (oracle start): ppc_true 78-10 (p=3.3e-14, mean +0.061); kinds_coverage 64-15 (p=2.3e-08, mean +0.108); proxy_f1 77-13 (p=3.2e-12, mean +0.035)
- QSB-Auto (hybrid) vs SEALS (LR): ppc_true 5-81 (p=9.6e-19, mean -0.105); kinds_coverage 16-54 (p=5.9e-06, mean -0.096); proxy_f1 34-56 (p=2.6e-02, mean -0.010)
- QSB-Auto (hybrid) vs Keywords, Qwen-written (LR): ppc_true 81-7 (p=4.5e-17, mean +0.076); kinds_coverage 60-20 (p=8.6e-06, mean +0.202); proxy_f1 85-5 (p=7.5e-20, mean +0.242)
- QSB-Anchor (LR) vs AnchorAL-LR (query start): ppc_true 87-3 (p=2.0e-22, mean +0.093); kinds_coverage 72-5 (p=2.8e-16, mean +0.238); proxy_f1 71-19 (p=3.1e-08, mean +0.042)
- QSB-Anchor (LR) vs AnchorAL-LR (oracle start): ppc_true 81-4 (p=1.1e-19, mean +0.098); kinds_coverage 71-10 (p=1.8e-12, mean +0.158); proxy_f1 72-18 (p=8.1e-09, mean +0.037)
- QSB-Anchor (LR) vs SEALS (LR): ppc_true 4-83 (p=3.0e-20, mean -0.068); kinds_coverage 20-45 (p=2.6e-03, mean -0.046); proxy_f1 37-53 (p=1.1e-01, mean -0.008)
- QSB-Anchor (LR) vs Keywords, Qwen-written (LR): ppc_true 88-2 (p=6.6e-24, mean +0.113); kinds_coverage 71-9 (p=4.4e-13, mean +0.251); proxy_f1 84-6 (p=1.1e-18, mean +0.244)
- QSB, synthetic seeds (LR) vs AnchorAL-LR (query start): ppc_true 88-2 (p=6.6e-24, mean +0.130); kinds_coverage 73-7 (p=5.8e-15, mean +0.266); proxy_f1 71-19 (p=3.1e-08, mean +0.051)
- QSB, synthetic seeds (LR) vs AnchorAL-LR (oracle start): ppc_true 86-4 (p=4.3e-21, mean +0.135); kinds_coverage 73-11 (p=2.2e-12, mean +0.186); proxy_f1 72-18 (p=8.1e-09, mean +0.045)
- QSB, synthetic seeds (LR) vs SEALS (LR): ppc_true 9-78 (p=7.5e-15, mean -0.031); kinds_coverage 24-35 (p=1.9e-01, mean -0.018); proxy_f1 41-49 (p=4.6e-01, mean +0.000)
- QSB, synthetic seeds (LR) vs Keywords, Qwen-written (LR): ppc_true 89-0 (p=3.2e-27, mean +0.149); kinds_coverage 73-7 (p=5.8e-15, mean +0.279); proxy_f1 84-6 (p=1.1e-18, mean +0.252)
- QSB-Switch (F1 mode) vs AnchorAL-LR (query start): ppc_true 88-2 (p=6.6e-24, mean +0.130); kinds_coverage 73-7 (p=5.8e-15, mean +0.267); proxy_f1 63-27 (p=1.9e-04, mean +0.029)
- QSB-Switch (F1 mode) vs AnchorAL-LR (oracle start): ppc_true 86-4 (p=4.3e-21, mean +0.135); kinds_coverage 73-11 (p=2.2e-12, mean +0.187); proxy_f1 65-25 (p=3.0e-05, mean +0.024)
- QSB-Switch (F1 mode) vs SEALS (LR): ppc_true 9-78 (p=7.5e-15, mean -0.031); kinds_coverage 24-34 (p=2.4e-01, mean -0.017); proxy_f1 37-53 (p=1.1e-01, mean -0.021)
- QSB-Switch (F1 mode) vs Keywords, Qwen-written (LR): ppc_true 89-0 (p=3.2e-27, mean +0.150); kinds_coverage 73-7 (p=5.8e-15, mean +0.281); proxy_f1 84-6 (p=1.1e-18, mean +0.231)
- QSB (LR) above AnchorAL-LR (query start) on all three values in 15/18 settings
- QSB (LR) above AnchorAL-LR (oracle start) on all three values in 13/18 settings
- QSB (LR) above SEALS (LR) on all three values in 0/18 settings
- QSB (LR) above Keywords, Qwen-written (LR) on all three values in 16/18 settings
- QSB+BERT above AnchorAL-LR (query start) on all three values in 13/18 settings
- QSB+BERT above AnchorAL-LR (oracle start) on all three values in 15/18 settings
- QSB+BERT above SEALS (LR) on all three values in 0/18 settings
- QSB+BERT above Keywords, Qwen-written (LR) on all three values in 16/18 settings
- QSB-Auto (LR) above AnchorAL-LR (query start) on all three values in 13/18 settings
- QSB-Auto (LR) above AnchorAL-LR (oracle start) on all three values in 13/18 settings
- QSB-Auto (LR) above SEALS (LR) on all three values in 0/18 settings
- QSB-Auto (LR) above Keywords, Qwen-written (LR) on all three values in 13/18 settings
- QSB-Auto (hybrid) above AnchorAL-LR (query start) on all three values in 12/18 settings
- QSB-Auto (hybrid) above AnchorAL-LR (oracle start) on all three values in 13/18 settings
- QSB-Auto (hybrid) above SEALS (LR) on all three values in 0/18 settings
- QSB-Auto (hybrid) above Keywords, Qwen-written (LR) on all three values in 13/18 settings
- QSB-Anchor (LR) above AnchorAL-LR (query start) on all three values in 15/18 settings
- QSB-Anchor (LR) above AnchorAL-LR (oracle start) on all three values in 13/18 settings
- QSB-Anchor (LR) above SEALS (LR) on all three values in 0/18 settings
- QSB-Anchor (LR) above Keywords, Qwen-written (LR) on all three values in 16/18 settings
- QSB, synthetic seeds (LR) above AnchorAL-LR (query start) on all three values in 14/18 settings
- QSB, synthetic seeds (LR) above AnchorAL-LR (oracle start) on all three values in 13/18 settings
- QSB, synthetic seeds (LR) above SEALS (LR) on all three values in 0/18 settings
- QSB, synthetic seeds (LR) above Keywords, Qwen-written (LR) on all three values in 16/18 settings
- QSB-Switch (F1 mode) above AnchorAL-LR (query start) on all three values in 13/18 settings
- QSB-Switch (F1 mode) above AnchorAL-LR (oracle start) on all three values in 11/18 settings
- QSB-Switch (F1 mode) above SEALS (LR) on all three values in 0/18 settings
- QSB-Switch (F1 mode) above Keywords, Qwen-written (LR) on all three values in 16/18 settings

QSB-Anchor (LR) vs plain QSB, paired over (setting, seed):
- QSB-Anchor (LR) vs QSB (LR): ppc_true 22-65 (p=4.3e-06, mean -0.017); kinds_coverage 25-35 (p=2.5e-01, mean -0.018); proxy_f1 33-55 (p=2.5e-02, mean -0.005)

QSB, synthetic seeds (LR) vs plain QSB, paired over (setting, seed):
- QSB, synthetic seeds (LR) vs QSB (LR): ppc_true 51-29 (p=1.8e-02, mean +0.020); kinds_coverage 33-26 (p=4.3e-01, mean +0.010); proxy_f1 43-45 (p=9.2e-01, mean +0.004)

QSB-Switch (F1 mode) vs plain QSB, paired over (setting, seed):
- QSB-Switch (F1 mode) vs QSB (LR): ppc_true 52-30 (p=2.0e-02, mean +0.020); kinds_coverage 34-26 (p=3.7e-01, mean +0.011); proxy_f1 33-57 (p=1.5e-02, mean -0.018)

## Budget curve (all budgets; settings = task x positive rate, mean over seeds)

### gold

|                             |   ('ppc_true', 500) |   ('ppc_true', 1000) |   ('ppc_true', 2000) |   ('ppc_true', 5000) |   ('kinds_coverage', 500) |   ('kinds_coverage', 1000) |   ('kinds_coverage', 2000) |   ('kinds_coverage', 5000) |   ('proxy_f1', 500) |   ('proxy_f1', 1000) |   ('proxy_f1', 2000) |   ('proxy_f1', 5000) |   ('t_total_s', 500) |   ('t_total_s', 1000) |   ('t_total_s', 2000) |   ('t_total_s', 5000) |
|:----------------------------|--------------------:|---------------------:|---------------------:|---------------------:|--------------------------:|---------------------------:|---------------------------:|---------------------------:|--------------------:|---------------------:|---------------------:|---------------------:|---------------------:|----------------------:|----------------------:|----------------------:|
| Chung (random+LR)           |               0.022 |                0.02  |                0.02  |                0.019 |                     0.318 |                      0.409 |                      0.576 |                      0.753 |               0.251 |                0.301 |                0.364 |                0.404 |               46.509 |                46.509 |                46.843 |                46.931 |
| LTS (BERT)                  |               0.044 |                0.066 |                0.058 |                0.054 |                     0.357 |                      0.499 |                      0.623 |                      0.839 |               0.185 |                0.276 |                0.319 |                0.44  |              181.811 |               198.494 |               210.259 |               226.803 |
| SEALS (LR)                  |               0.28  |                0.249 |                0.194 |                0.122 |                     0.592 |                      0.797 |                      0.896 |                      0.968 |               0.317 |                0.39  |                0.445 |                0.473 |               47.644 |                48.925 |                51.481 |                61.127 |
| Keywords, Qwen-written (LR) |               0.048 |                0.03  |                0.024 |                0.02  |                     0.4   |                      0.446 |                      0.534 |                      0.763 |               0.184 |                0.203 |                0.238 |                0.368 |               50.807 |                50.808 |                46.511 |                46.591 |
| AnchorAL-LR (query start)   |               0.104 |                0.108 |                0.092 |                0.072 |                     0.469 |                      0.687 |                      0.834 |                      0.918 |               0.351 |                0.434 |                0.458 |                0.47  |               49.462 |                50.833 |                53.64  |                65.17  |
| AnchorAL-LR (oracle start)  |               0.107 |                0.111 |                0.101 |                0.078 |                     0.61  |                      0.74  |                      0.842 |                      0.927 |               0.419 |                0.439 |                0.463 |                0.471 |               47.46  |                48.821 |                51.784 |                63.271 |
| QSB (LR)                    |               0.221 |                0.204 |                0.163 |                0.106 |                     0.616 |                      0.783 |                      0.888 |                      0.951 |               0.38  |                0.42  |                0.455 |                0.467 |               50.343 |                52.459 |                68.654 |               136.522 |
| QSB+BERT                    |               0.221 |                0.204 |                0.163 |                0.106 |                     0.616 |                      0.783 |                      0.888 |                      0.951 |               0.381 |                0.432 |                0.503 |                0.522 |               98.901 |               112.605 |               134.712 |               247.1   |
| QSB-Auto (LR)               |               0.173 |                0.165 |                0.133 |                0.085 |                     0.599 |                      0.77  |                      0.889 |                      0.952 |               0.389 |                0.425 |                0.461 |                0.471 |               50.337 |                52.376 |                67.614 |               132.315 |
| QSB-Auto (hybrid)           |               0.173 |                0.165 |                0.133 |                0.085 |                     0.599 |                      0.77  |                      0.889 |                      0.952 |               0.408 |                0.452 |                0.487 |                0.498 |               58.322 |                62.201 |                77.059 |               148.923 |
| QSB-Anchor (LR)             |               0.195 |                0.189 |                0.159 |                0.111 |                     0.622 |                      0.801 |                      0.888 |                      0.954 |               0.399 |                0.427 |                0.455 |                0.47  |               49.631 |                50.852 |                53.534 |                61.993 |
| QSB, synthetic seeds (LR)   |               0.255 |                0.216 |                0.169 |                0.108 |                     0.653 |                      0.821 |                      0.902 |                      0.962 |               0.38  |                0.428 |                0.453 |                0.466 |               49.094 |                49.572 |                50.516 |                53.749 |
| QSB-Switch (F1 mode)        |               0.255 |                0.216 |                0.169 |                0.108 |                     0.653 |                      0.821 |                      0.902 |                      0.961 |               0.419 |                0.466 |                0.509 |                0.528 |               61.513 |                62.353 |               136.36  |               245.221 |

- budget 500: QSB (LR) beats BOTH papers on all three values in 7/9 settings; not in: lts_shark|natural|500, toxic_conv|natural|500
- budget 1000: QSB (LR) beats BOTH papers on all three values in 7/9 settings; not in: jigsaw_severe|natural|1000, toxic_conv|natural|1000
- budget 2000: QSB (LR) beats BOTH papers on all three values in 7/9 settings; not in: lts_shark|natural|2000, toxic_conv|natural|2000
- budget 5000: QSB (LR) beats BOTH papers on all three values in 6/9 settings; not in: jigsaw_severe|natural|5000, lts_shark|natural|5000, toxic_conv|natural|5000

### llm

|                             |   ('ppc_true', 500) |   ('ppc_true', 1000) |   ('ppc_true', 2000) |   ('ppc_true', 5000) |   ('kinds_coverage', 500) |   ('kinds_coverage', 1000) |   ('kinds_coverage', 2000) |   ('kinds_coverage', 5000) |   ('proxy_f1', 500) |   ('proxy_f1', 1000) |   ('proxy_f1', 2000) |   ('proxy_f1', 5000) |   ('t_total_s', 500) |   ('t_total_s', 1000) |   ('t_total_s', 2000) |   ('t_total_s', 5000) |
|:----------------------------|--------------------:|---------------------:|---------------------:|---------------------:|--------------------------:|---------------------------:|---------------------------:|---------------------------:|--------------------:|---------------------:|---------------------:|---------------------:|---------------------:|----------------------:|----------------------:|----------------------:|
| Chung (random+LR)           |               0.022 |                0.02  |                0.02  |                0.019 |                     0.318 |                      0.409 |                      0.576 |                      0.753 |               0.24  |                0.287 |                0.31  |                0.332 |               46.516 |                46.519 |                46.864 |                47.008 |
| LTS (BERT)                  |               0.045 |                0.057 |                0.055 |                0.046 |                     0.391 |                      0.563 |                      0.741 |                      0.889 |               0.199 |                0.267 |                0.322 |                0.342 |              160.326 |               174.913 |               184.653 |               237.036 |
| SEALS (LR)                  |               0.268 |                0.215 |                0.166 |                0.105 |                     0.661 |                      0.772 |                      0.868 |                      0.944 |               0.366 |                0.385 |                0.425 |                0.425 |               47.673 |                48.87  |                51.581 |                60.378 |
| Keywords, Qwen-written (LR) |               0.048 |                0.03  |                0.024 |                0.02  |                     0.4   |                      0.446 |                      0.534 |                      0.763 |               0.134 |                0.137 |                0.153 |                0.268 |               50.793 |                50.842 |                46.513 |                46.595 |
| AnchorAL-LR (query start)   |               0.069 |                0.054 |                0.042 |                0.034 |                     0.366 |                      0.491 |                      0.596 |                      0.773 |               0.331 |                0.355 |                0.359 |                0.375 |               49.784 |                50.82  |                54.087 |                64.74  |
| AnchorAL-LR (oracle start)  |               0.058 |                0.054 |                0.043 |                0.033 |                     0.461 |                      0.552 |                      0.66  |                      0.826 |               0.343 |                0.353 |                0.358 |                0.373 |               47.506 |                48.77  |                52.044 |                62.793 |
| QSB (LR)                    |               0.199 |                0.167 |                0.133 |                0.086 |                     0.627 |                      0.741 |                      0.847 |                      0.928 |               0.364 |                0.409 |                0.42  |                0.411 |               50.967 |                53.753 |                69.431 |               132.336 |
| QSB+BERT                    |               0.199 |                0.167 |                0.133 |                0.086 |                     0.627 |                      0.741 |                      0.847 |                      0.928 |               0.336 |                0.372 |                0.396 |                0.41  |              101.819 |               114.088 |               137.212 |               244.915 |
| QSB-Auto (LR)               |               0.142 |                0.114 |                0.082 |                0.055 |                     0.561 |                      0.701 |                      0.777 |                      0.884 |               0.35  |                0.39  |                0.39  |                0.381 |               50.727 |                53.01  |                66.695 |               127.153 |
| QSB-Auto (hybrid)           |               0.142 |                0.114 |                0.082 |                0.055 |                     0.561 |                      0.701 |                      0.777 |                      0.884 |               0.363 |                0.412 |                0.408 |                0.404 |               88.276 |                92.571 |               117.401 |               208.053 |
| QSB-Anchor (LR)             |               0.175 |                0.153 |                0.123 |                0.084 |                     0.59  |                      0.736 |                      0.847 |                      0.943 |               0.358 |                0.394 |                0.417 |                0.408 |               50.138 |                51.425 |                54.966 |                65.297 |
| QSB, synthetic seeds (LR)   |               0.228 |                0.19  |                0.143 |                0.091 |                     0.631 |                      0.788 |                      0.862 |                      0.941 |               0.369 |                0.408 |                0.422 |                0.418 |               49.506 |                50.12  |                51.914 |                56.539 |
| QSB-Switch (F1 mode)        |               0.228 |                0.19  |                0.143 |                0.09  |                     0.631 |                      0.788 |                      0.864 |                      0.937 |               0.361 |                0.397 |                0.388 |                0.413 |               75.351 |                81.23  |               121.283 |               215.329 |

- budget 500: QSB (LR) beats BOTH papers on all three values in 7/9 settings; not in: lts_shark|natural|500, toxic_conv|natural|500
- budget 1000: QSB (LR) beats BOTH papers on all three values in 6/9 settings; not in: jigsaw_severe|natural|1000, lts_shark|natural|1000, toxic_conv|natural|1000
- budget 2000: QSB (LR) beats BOTH papers on all three values in 5/9 settings; not in: jigsaw_severe|natural|2000, lts_shark|natural|2000, toxic_conv|0.01|2000, toxic_conv|natural|2000
- budget 5000: QSB (LR) beats BOTH papers on all three values in 5/9 settings; not in: jigsaw_severe|natural|5000, lts_shark|natural|5000, toxic_conv|0.01|5000, toxic_conv|natural|5000
