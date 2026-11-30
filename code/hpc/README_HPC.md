# Project 6 on NYU Burst: the whole comparison on A100s

Everything runs on the HPC: a real LLM (Qwen2.5-14B-Instruct, vLLM) labels every row, then Chung et al.,
LTS (BERT), QSB, QSB+BERT and QSB-Auto run on 5 seeds x 9 settings x 2 budgets, under real-LLM labels
and under gold labels. Every value is measured on the A100: positives per LLM call, kinds of positives,
gold F1 (plus precision, recall, accuracy, AP), time of every stage (embedding, clustering, sampling,
training, proxy inference, LLM labeling) and the exact LLM tokens each method spends.

Same workflow as the NYC project: `https://ood.burst.hpc.nyu.edu/` (NYU VPN off campus) → Interactive
Apps → Jupyter Notebook (CPU, GPU = 0) → its terminal has `sbatch`.

## Jobs and A100 time

All jobs ask for 7 hours or less so they queue quickly.

| Job | Partition | Resources | Wall limit | Expected |
| --- | --- | --- | --- | --- |
| `setup_cpu`: conda env, vLLM, downloads Qwen2.5-14B (~30 GB), bert-base, MiniLM | `n2c48m24` | 2 CPU, 12 GB | 2 h | 30–60 min |
| `prep_label_gpu`: MiniLM embeddings (timed) + Qwen labels for all ~434k prompts | `c12m85-a100-1` | 1 A100, 8 CPU, 64 GB | 5 h | 2.5–3.5 h |
| `exp_gpu` array 0–9: gold labels (0–4) and Qwen labels (5–9), seed = i mod 5 | `c12m85-a100-1` | 1 A100 each | 6 h each | 1.5–2.5 h each |
| `summary_cpu`: tables, sign tests, results zip | `n2c48m24` | 2 CPU | 30 min | 2 min |

Expected total: **about 20–30 A100-hours** (at most 65 if every job used its full limit).

## Account

The NYC project used `cs_gy_6643-2026fa` (Computer Vision course). Use the account this project is
allowed to charge; list yours with:

```bash
sacctmgr -nP show assoc user=$USER format=account | sort -u
```

## Run

1. Upload `p6_full_hpc.zip` and `SHA256SUMS` with OOD Files to `/scratch/<netid>/p6_llm/upload/`.
2. In the Jupyter terminal:

```bash
cd /scratch/$USER/p6_llm/upload
sha256sum -c SHA256SUMS
python -m zipfile -e p6_full_hpc.zip ..
cd ../p6
bash hpc/run_all.sh <ACCOUNT>
squeue -u $USER
```

`run_all.sh` submits the four steps with dependencies (setup → labels → 10 experiment jobs →
summary) and prints the job ids.

3. Watch progress:
   - `tail -f logs/setup-<id>.out`: ends with `SETUP_COMPLETE`
   - `tail -f logs/prep-label-<id>.out`: `EMBED ...`, then `SMOKE <task>: parse rate ...` (the job stops
     itself if Qwen's answers do not parse), then one `SHARD ...` line per 20k rows
   - `tail -f logs/exp-<arrayid>_<i>.out` and `repro/results/{gold,llm}/run.log`
4. When `logs/summary-<id>.out` says `RESULTS_PACKED`, download `/scratch/$USER/p6_llm/p6/p6_results.zip`
   with OOD Files and send it back. `repro/results/summary_hpc.md` inside it already holds the tables.

## If something stops

- Preempted or out of time: submit the same file again with `bash hpc/submit.sh <ACCOUNT> hpc/<file>.sbatch`.
  Finished label shards and finished (task, rate, seed) result files are skipped.
- One experiment task failed: `bash hpc/submit.sh <ACCOUNT> hpc/exp_gpu.sbatch --array=<i>`.
- The summary can be rerun any time: `bash hpc/submit.sh <ACCOUNT> hpc/summary_cpu.sbatch`.
- Optional weak labeler: set the 7B lines in `hpc/config.env`, rerun setup and `prep_label_gpu`
  (`label_vllm.py` only), then the `llm` experiment tasks (5–9) with a new `--tag`.

## Layout

- `Data-Engineering-Final-Project-21eaf82…/`: the pinned QSB repository (nhs) and the four tasks' data
  (texts, gold labels, splits; embeddings are rebuilt and timed on the A100)
- `tri/`: shared metrics (kinds coverage)
- `repro/`: `run_repro.py` (all methods), `lts_bert.py` (faithful LTS), `qsb_auto.py`, `label_vllm.py`,
  `hpc_prep.py`, `summarize_hpc.py`, the prompts, and the 476 real Gemini answers used for the Gemini
  token comparison
- `hpc/`: Slurm scripts; `submit.sh` clears the OOD scheduler overrides (`SLURM_GET_USER_ENV`,
  `SLURM_EXPORT_ENV=NONE`) that held jobs in the NYC project
