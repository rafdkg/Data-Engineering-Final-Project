#!/bin/bash
#SBATCH --job-name=p6-summary
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=logs/summary-%j.out
#SBATCH --error=logs/summary-%j.err
set -euo pipefail
export SLURM_EXPORT_ENV=ALL
cd "${SLURM_SUBMIT_DIR:?submit from the p6 directory}"
source hpc/config.env
source "$P6_ROOT/env/activate.sh"
python repro/summarize_hpc.py "$TAG"
extra=()
[[ -f "repro/llm_out/$TAG/assets.json" ]] && extra+=("repro/llm_out/$TAG/assets.json")
python -m zipfile -c p6_results.zip repro/results "repro/llm_out/$TAG/summary.json" "${extra[@]}" logs
echo "RESULTS_PACKED $PWD/p6_results.zip"
