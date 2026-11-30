# Update: the remaining Direction B baselines (SEALS, LLM keyword rules, LLM synthetic positives)

1. One A100 job (~15 min, < 0.5 A100-hours): Qwen2.5-14B reads each task's labelling definition and writes
   up to 40 keywords and 20 synthetic positive examples; MiniLM embeds the examples.
2. One CPU array (10 tasks, ~2-3 min each, 0 A100-hours), 9 settings x budgets 500/2,000 x 5 seeds, gold and Qwen labels:
   - `seals`: SEALS (Coleman et al., AAAI 2022), most-likely-positive criterion, query Top-K seeds
   - `keyword_llm`: keyword sampling with Qwen's list (the knowledge-based sampling baseline of LTS)
   - `qsb_synth`: QSB whose seeds are the rows nearest Qwen's synthetic positives
3. A new summary job rewrites `p6_results.zip` (now also with `assets.json`: the keywords and examples Qwen wrote).

## Install and submit (Jupyter terminal)

```bash
cd /scratch/$USER/p6_llm/upload
sed 's/\r$//' SHA256SUMS_extra | sha256sum -c -
python -m zipfile -e p6_extra_update.zip ..
cd ../p6
bash hpc/run_extra.sh cs_gy_6643-2026fa
squeue -u $USER
```

Logs: `logs/assets-<id>.out` (prints a few keywords and one example per task), `logs/extra-<id>_<i>.out`.
