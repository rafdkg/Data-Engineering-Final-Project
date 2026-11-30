#!/bin/bash
#SBATCH --job-name=p6-budget-gpu
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-19
#SBATCH --requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=logs/budget-gpu-%A_%a.out
#SBATCH --error=logs/budget-gpu-%A_%a.err
# Budget curve, BERT methods (+ Chung and QSB, whose rows QSB+BERT reuses): budgets 1,000 and 5,000.
# Task i: gold (0-9) or Qwen labels (10-19); seed = i mod 5; budget 1,000 for (i/5) even, 5,000 for odd.
# Finished (task, rate, seed) files are skipped on requeue.
set -euo pipefail
export SLURM_EXPORT_ENV=ALL
cd "${SLURM_SUBMIT_DIR:?submit from the p6 directory}"
source hpc/gpu_env.sh
i=${SLURM_ARRAY_TASK_ID:?array job}
seed=$((i % 5))
if (( (i / 5) % 2 == 0 )); then budget=1000; else budget=5000; fi
if (( i < 10 )); then labeler=reference; cond=gold; else labeler=llm; cond=llm; fi
echo "BUDGET_GPU_STARTED task=$i seed=$seed budget=$budget labeler=$labeler node=${SLURMD_NODENAME:-unknown} restart=${SLURM_RESTART_COUNT:-0}"
python -u repro/run_repro.py --seeds "$seed" --labeler "$labeler" --llm-tag "$TAG" --tag "${cond}_budget_${budget}_gpu" \
    --methods chung qsb qsb_bert qsb_auto qsb_auto_hy lts_bert --budgets "$budget"
echo "BUDGET_GPU_DONE task=$i"
