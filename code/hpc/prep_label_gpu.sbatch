#!/bin/bash
#SBATCH --job-name=p6-prep-label
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=logs/prep-label-%j.out
#SBATCH --error=logs/prep-label-%j.err
# 1) MiniLM embeddings of every table on the A100 (timed) + shared caches,
# 2) Qwen labels for every row (resumable shards). Expected ~2.5-3.5 A100-hours.
set -euo pipefail
export SLURM_EXPORT_ENV=ALL
cd "${SLURM_SUBMIT_DIR:?submit from the p6 directory}"
source hpc/gpu_env.sh
echo "PREP_LABEL_STARTED node=${SLURMD_NODENAME:-unknown} job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0}"
if [[ ! -f repro/results/embed_timing.json ]]; then
    python -u repro/hpc_prep.py
fi
python -u repro/label_vllm.py --model "$MODEL_DIR" --tag "$TAG"
