#!/bin/bash
# Resubmit everything after setup (the env is ready): prep + Qwen labels (A100; finished shards are
# skipped) -> experiments (A100 array) + AnchorAL (CPU array) -> summary (CPU)
#   bash hpc/resume.sh <account>
set -euo pipefail
account=${1:?slurm account}
cd "$(dirname "$0")/.."
source hpc/config.env
[[ -f "$P6_ROOT/env/env_ready.json" ]] || { echo "env not ready: run bash hpc/run_all.sh $account"; exit 1; }
p=$(bash hpc/submit.sh "$account" hpc/prep_label_gpu.sbatch)
e=$(bash hpc/submit.sh "$account" hpc/exp_gpu.sbatch "--dependency=afterok:$p")
a=$(bash hpc/submit.sh "$account" hpc/exp_anchor_cpu.sbatch "--dependency=afterok:$p")
m=$(bash hpc/submit.sh "$account" hpc/summary_cpu.sbatch "--dependency=afterany:$e:$a")
printf 'SUBMITTED prep_label=%s experiments=%s anchoral=%s summary=%s\n' "$p" "$e" "$a" "$m"
echo "watch: squeue -u $USER ; grep -E 'SMOKE|TOKEN_CUT|SHARD|TASK_DONE|ALL_DONE' logs/prep-label-$p.out"
