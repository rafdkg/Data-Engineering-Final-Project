#!/bin/bash
# Budget curve at 1,000 and 5,000 labels: A100 array (BERT methods) + CPU array (LR-only methods) -> summary.
#   bash hpc/run_budget.sh <account> [assets job id] [extra array job id]
# The CPU array waits for the assets job if it is still queued; the summary also waits for the extra array,
# so the final p6_results.zip holds every method.
set -euo pipefail
account=${1:?slurm account}
assets=${2:-}
extra=${3:-}
cd "$(dirname "$0")/.."
source hpc/config.env
queued() { [[ -n "$1" ]] && squeue -h -j "$1" 2>/dev/null | grep -q .; }
g=$(bash hpc/submit.sh "$account" hpc/exp_budget_gpu.sbatch)
cdep=""
if queued "$assets"; then cdep="--dependency=afterok:$assets"; fi
c=$(bash hpc/submit.sh "$account" hpc/exp_budget_cpu.sbatch $cdep)
sdep="afterany:$g:$c"
if queued "$extra"; then sdep="$sdep:$extra"; fi
m=$(bash hpc/submit.sh "$account" hpc/summary_cpu.sbatch "--dependency=$sdep")
printf 'SUBMITTED budget_gpu=%s budget_cpu=%s summary=%s\n' "$g" "$c" "$m"
echo "watch: squeue -u $USER"
