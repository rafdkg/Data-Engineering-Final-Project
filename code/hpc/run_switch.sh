#!/bin/bash
# QSB-Switch (A100 array) + trade-off measurements (CPU array) -> summary (rewrites p6_results.zip).
#   bash hpc/run_switch.sh <account>
set -euo pipefail
account=${1:?slurm account}
cd "$(dirname "$0")/.."
source hpc/config.env
g=$(bash hpc/submit.sh "$account" hpc/exp_switch_gpu.sbatch)
c=$(bash hpc/submit.sh "$account" hpc/exp_neff_cpu.sbatch)
m=$(bash hpc/submit.sh "$account" hpc/summary_cpu.sbatch "--dependency=afterany:$g:$c")
printf 'SUBMITTED switch_gpu=%s neff_cpu=%s summary=%s\n' "$g" "$c" "$m"
echo "watch: squeue -u $USER"
