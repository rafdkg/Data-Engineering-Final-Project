#!/bin/bash
#SBATCH --job-name=p6-exp
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-9
#SBATCH --requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=logs/exp-%A_%a.out
#SBATCH --error=logs/exp-%A_%a.err
# Array task i: condition = gold labels (i < 5) or real Qwen labels (i >= 5), seed = i % 5.
# Each task: 9 settings x 2 budgets x 6 methods (Chung, LTS-BERT, QSB, QSB+BERT, QSB-Auto LR and hybrid).
# Expected ~1.5-2.5 A100-hours per task; finished (task, rate, seed) files are skipped on requeue.
set -euo pipefail
export SLURM_EXPORT_ENV=ALL
cd "${SLURM_SUBMIT_DIR:?submit from the p6 directory}"
source hpc/gpu_env.sh
i=${SLURM_ARRAY_TASK_ID:?array job}
seed=$((i % 5))
if (( i < 5 )); then labeler=reference; tag=gold; else labeler=llm; tag=llm; fi
echo "EXP_STARTED task=$i seed=$seed labeler=$labeler node=${SLURMD_NODENAME:-unknown} restart=${SLURM_RESTART_COUNT:-0}"
python -u repro/run_repro.py --seeds "$seed" --labeler "$labeler" --llm-tag "$TAG" --tag "$tag"
echo "EXP_DONE task=$i"
