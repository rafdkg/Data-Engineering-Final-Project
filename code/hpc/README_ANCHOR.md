# Update: AnchorAL (Lesci & Vlachos, NAACL 2024) as a third baseline

Adds AnchorAL's selection rule (class anchors by k-means++, the 50 nearest unlabelled rows of each
anchor, a subpool of at most 1,000, the 25 rows of highest predictive entropy per round) with the
benchmark's LR proxy, the same proxy QSB and Chung use. Two cold starts: the paper's (5 known
positives, an oracle advantage) and a fair one (QSB's query seeds). Same 9 settings, budgets 500 and
2,000, 5 seeds, gold labels and Qwen labels. The jobs already submitted are not changed.

Cost: 10 CPU tasks on `n2c48m24` (4 CPUs, 24 GB, 2 h limit, ~10-20 min each). No GPU, 0 A100-hours.

## Install and submit (Jupyter terminal)

1. Upload `p6_anchor_update.zip` and `SHA256SUMS_anchor` to `/scratch/<netid>/p6_llm/upload/`.
2. Run:

```bash
cd /scratch/$USER/p6_llm/upload
sed 's/\r$//' SHA256SUMS_anchor | sha256sum -c -
python -m zipfile -e p6_anchor_update.zip ..
cd ../p6
bash hpc/run_anchor.sh cs_gy_6643-2026fa 45023 45024
squeue -u $USER
```

The AnchorAL array waits for the Qwen labels (job 45023). `run_anchor.sh` also submits a second
summary job that waits for both arrays; it overwrites `p6_results.zip` with the complete tables.

Logs: `logs/anchor-<id>_<i>.out`; results: `repro/results/{gold,llm}_anchor_lr/`.
