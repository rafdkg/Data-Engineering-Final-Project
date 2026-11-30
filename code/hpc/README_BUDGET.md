# Update: budget curve at 1,000 and 5,000 LLM labels

The headline results stay at the papers' operating points (500 = Chung's range, 2,000 = LTS's setting).
This adds 1,000 and 5,000 labels for every method, to show where QSB's advantage shrinks as the budget grows.

- A100 array, 20 tasks (gold/Qwen labels x 5 seeds x budget 1,000 or 5,000), <= 6 h each:
  Chung, QSB, QSB+BERT, QSB-Auto (LR and hybrid), LTS. Expected ~30-40 A100-hours in total (LTS's BERT dominates).
- CPU array, 10 tasks: AnchorAL (both starts), SEALS, Qwen keywords, QSB with synthetic seeds, QSB-Anchor.
- A summary job waiting for both arrays (and the running extra array) rewrites p6_results.zip.
  The headline tables keep 500/2,000 only; a separate "Budget curve" section shows all four budgets.

```bash
cd /scratch/$USER/p6_llm/upload
sed 's/\r$//' SHA256SUMS_budget | sha256sum -c -
python -m zipfile -e p6_budget_update.zip ..
cd ../p6
bash hpc/run_budget.sh cs_gy_6643-2026fa 46032 46033
squeue -u $USER
```
