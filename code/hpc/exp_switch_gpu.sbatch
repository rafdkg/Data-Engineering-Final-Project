#!/bin/bash
#SBATCH --job-name=p6-switch-gpu
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-19
#SBATCH --requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=logs/switch-gpu-%A_%a.out
#SBATCH --error=logs/switch-gpu-%A_%a.err
# QSB-Switch (F1 mode): QSB with Qwen's synthetic seeds; BERT final proxy when the labeler passes the audit and
# (the prevalence switch fired or budget >= 2,000), else LR. All 9 settings, all four budgets.
# Task i: gold (0-9) or Qwen labels (10-19); seed = i mod 5; budgets 500+2000 for (i/5) even, 1000+5000 for odd.
# Finished (task, rate, seed) files are skipped on requeue.
set -euo pipefail
export SLURM_EXPORT_ENV=ALL
cd "${SLURM_SUBMIT_DIR:?submit from the p6 directory}"
source hpc/gpu_env.sh
i=${SLURM_ARRAY_TASK_ID:?array job}
seed=$((i % 5))
if (( (i / 5) % 2 == 0 )); then budgets="500 2000"; pair=a; else budgets="1000 5000"; pair=b; fi
if (( i < 10 )); then labeler=reference; cond=gold; else labeler=llm; cond=llm; fi
ls Data-Engineering-Final-Project-*/data/lts_shark/synth_emb_${TAG}.npy > /dev/null || { echo "LLM assets missing"; exit 1; }
echo "SWITCH_STARTED task=$i seed=$seed budgets=$budgets labeler=$labeler node=${SLURMD_NODENAME:-unknown} restart=${SLURM_RESTART_COUNT:-0}"
python -u repro/run_repro.py --seeds "$seed" --labeler "$labeler" --llm-tag "$TAG" --tag "${cond}_switch_${pair}" \
    --methods qsb_switch --budgets $budgets
echo "SWITCH_DONE task=$i"
