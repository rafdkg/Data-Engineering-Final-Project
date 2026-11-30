#!/bin/bash
#SBATCH --job-name=p6-qa-dev
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=logs/qa-dev-%j.out
#SBATCH --error=logs/qa-dev-%j.err
# QSB-Anchor tuning on the 20 Newsgroups dev task only (seeds 100-102): 8 configs + QSB + AnchorAL, CPU.
# Writes repro/results/dev_anchor.csv and dev_anchor_choice.json (read by the evaluation array).
set -euo pipefail
export SLURM_EXPORT_ENV=ALL
cd "${SLURM_SUBMIT_DIR:?submit from the p6 directory}"
source hpc/config.env
source "$P6_ROOT/env/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "QA_DEV_STARTED node=${SLURMD_NODENAME:-unknown}"
python -u repro/dev_anchor.py
echo "QA_DEV_DONE"
