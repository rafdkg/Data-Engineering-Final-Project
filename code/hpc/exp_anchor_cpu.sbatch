#!/bin/bash
#SBATCH --job-name=p6-anchoral
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=logs/anchor-%A_%a.out
#SBATCH --error=logs/anchor-%A_%a.err
# AnchorAL (Lesci & Vlachos, NAACL 2024) selection with the benchmark's LR proxy, on CPU (no GPU needed).
# 9 settings x budgets 500 and 2,000; both cold starts (oracle = paper's 5 known positives, query = QSB's seeds).
# Task i: gold labels (0-4) or Qwen labels (5-9), seed = i mod 5. ~10-20 CPU-minutes per task.
set -euo pipefail
export SLURM_EXPORT_ENV=ALL
cd "${SLURM_SUBMIT_DIR:?submit from the p6 directory}"
source hpc/config.env
source "$P6_ROOT/env/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
TMPDIR=$(mktemp -d "/tmp/p6-$(id -un)-XXXXXX")
export TMPDIR
i=${SLURM_ARRAY_TASK_ID:?array job}
seed=$((i % 5))
if (( i < 5 )); then labeler=reference; cond=gold; else labeler=llm; cond=llm; fi
echo "ANCHOR_STARTED task=$i seed=$seed labeler=$labeler node=${SLURMD_NODENAME:-unknown}"
python -u repro/run_repro.py --seeds "$seed" --labeler "$labeler" --llm-tag "$TAG" --tag "${cond}_anchor_lr" \
    --methods anchoral_lr_query anchoral_lr_oracle --budgets 500 2000
echo "ANCHOR_DONE task=$i"
