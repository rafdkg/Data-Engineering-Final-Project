# Update: QSB-Switch (F1 mode) and trade-off measurements

1. A100 array, 20 tasks (gold / Qwen labels x 5 seeds x budgets {500, 2000} or {1000, 5000}), <= 4 h each:
   QSB-Switch = QSB seeded by Qwen's synthetic positives; BERT final proxy when the labeler passes a 100-row audit
   and (the prevalence switch fired or budget >= 2,000), else LR. Needs the Qwen assets from the earlier assets job.
2. CPU array, 10 tasks: re-runs the LR-only methods (same rows as before) to record how skewed each labelled sample
   is (n_eff, uncovered test mass, d2). Results go to results/neff_<cond>/, outside the main tables.
3. A summary job waits for both and rewrites p6_results.zip.

```bash
cd /scratch/$USER/p6_llm/upload
sed 's/\r$//' SHA256SUMS_switch | sha256sum -c -
python -m zipfile -e p6_switch_update.zip ..
cd ../p6
bash hpc/run_switch.sh cs_gy_6643-2026fa
squeue -u $USER
```
