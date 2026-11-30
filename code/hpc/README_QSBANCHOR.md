# Update: QSB-Anchor (QSB + AnchorAL's uncertainty slots), CPU only

QSB's bandit fills most of each batch; a share of it goes to AnchorAL's highest-entropy rows from the
neighbourhoods of labelled anchors (k-means++ anchors, 50 nearest rows each, subpool of 1,000).
The share and the anchor classes are tuned on the 20 Newsgroups dev task only (seeds 100-102), with a rule
fixed in advance: highest mean F1 among configs that keep >= 90% of QSB's positives per call and QSB's kinds
coverage (-0.01). The frozen config is then run on the 9 settings x budgets 500/2,000 x 5 seeds, with gold
labels and with the Qwen labels already on disk.

Cost: 1 dev job + 10 array tasks on `n2c48m24` (4 CPUs, 16 GB, 2 h limit each). 0 A100-hours.

## Install and submit (Jupyter terminal)

1. Upload `p6_qsbanchor_update.zip` and `SHA256SUMS_qsbanchor` to `/scratch/<netid>/p6_llm/upload/`.
2. Run:

```bash
cd /scratch/$USER/p6_llm/upload
sed 's/\r$//' SHA256SUMS_qsbanchor | sha256sum -c -
python -m zipfile -e p6_qsbanchor_update.zip ..
cd ../p6
bash hpc/run_qsbanchor.sh cs_gy_6643-2026fa
squeue -u $USER
```

The evaluation array waits for the dev job; a new summary job waits for the array and rewrites
`p6_results.zip` with every method, QSB-Anchor included.

Logs: `logs/qa-dev-<id>.out` (the chosen config is printed at the end), `logs/qa-<id>_<i>.out`.
Results: `repro/results/dev_anchor.csv`, `dev_anchor_choice.json`, `repro/results/{gold,llm}_anchor_qsb/`.
