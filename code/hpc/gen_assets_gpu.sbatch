#!/bin/bash
#SBATCH --job-name=p6-llm-assets
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=logs/assets-%j.out
#SBATCH --error=logs/assets-%j.err
# Qwen2.5-14B writes, per task, a keyword list and 20 synthetic positives from the labelling definition
# (8 prompts in total); MiniLM embeds the synthetic examples. ~15 min, mostly model loading.
set -euo pipefail
export SLURM_EXPORT_ENV=ALL
cd "${SLURM_SUBMIT_DIR:?submit from the p6 directory}"
source hpc/gpu_env.sh
echo "ASSETS_STARTED node=${SLURMD_NODENAME:-unknown} job=$SLURM_JOB_ID"
python -u repro/gen_llm_assets.py --model "$MODEL_DIR" --tag "$TAG"
