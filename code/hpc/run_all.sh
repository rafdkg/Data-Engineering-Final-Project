#!/bin/bash
# One command: setup (CPU) -> prep + Qwen labels (A100) -> 10 experiment jobs (A100 array)
#   + 10 AnchorAL jobs (CPU array) -> summary (CPU)
#   bash hpc/run_all.sh <account>
set -euo pipefail
account=${1:?slurm account}
cd "$(dirname "$0")/.."
s=$(bash hpc/submit.sh "$account" hpc/setup_cpu.sbatch)
p=$(bash hpc/submit.sh "$account" hpc/prep_label_gpu.sbatch "--dependency=afterok:$s")
e=$(bash hpc/submit.sh "$account" hpc/exp_gpu.sbatch "--dependency=afterok:$p")
a=$(bash hpc/submit.sh "$account" hpc/exp_anchor_cpu.sbatch "--dependency=afterok:$p")
m=$(bash hpc/submit.sh "$account" hpc/summary_cpu.sbatch "--dependency=afterany:$e:$a")
printf 'SUBMITTED setup=%s prep_label=%s experiments=%s anchoral=%s summary=%s\n' "$s" "$p" "$e" "$a" "$m"
echo "watch: squeue -u $USER ; tail -f logs/setup-$s.out logs/prep-label-$p.out"
