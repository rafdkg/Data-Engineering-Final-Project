#!/bin/bash
# Design-value sweep (CPU array, 40 tasks) -> summary (rewrites p6_results.zip with the new results/sweep_* folders).
#   bash hpc/run_sweep.sh <account>
set -euo pipefail
account=${1:?slurm account}
cd "$(dirname "$0")/.."
source hpc/config.env
c=$(bash hpc/submit.sh "$account" hpc/exp_sweep_cpu.sbatch)
m=$(bash hpc/submit.sh "$account" hpc/summary_cpu.sbatch "--dependency=afterany:$c")
printf 'SUBMITTED sweep_cpu=%s summary=%s\n' "$c" "$m"
echo "watch: squeue -u $USER"
