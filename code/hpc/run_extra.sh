#!/bin/bash
# Direction B baselines on Burst: Qwen writes keywords + synthetic positives (A100, ~15 min) ->
# SEALS / keywords / synthetic-seed QSB (CPU array) -> summary.
#   bash hpc/run_extra.sh <account>
set -euo pipefail
account=${1:?slurm account}
cd "$(dirname "$0")/.."
source hpc/config.env
[[ -f "$P6_ROOT/env/env_ready.json" ]] || { echo "env not ready"; exit 1; }
for t in toxic_conv jigsaw_threat jigsaw_severe lts_shark; do
    f=$(ls Data-Engineering-Final-Project-*/data/$t/labels_llm_${TAG}.npy 2>/dev/null || true)
    [[ -n "$f" ]] || { echo "Qwen labels for $t are missing"; exit 1; }
done
g=$(bash hpc/submit.sh "$account" hpc/gen_assets_gpu.sbatch)
e=$(bash hpc/submit.sh "$account" hpc/exp_extra_cpu.sbatch "--dependency=afterok:$g")
m=$(bash hpc/submit.sh "$account" hpc/summary_cpu.sbatch "--dependency=afterany:$e")
printf 'SUBMITTED assets=%s extra=%s summary=%s\n' "$g" "$e" "$m"
echo "watch: squeue -u $USER ; grep -E 'ASSETS|Error' logs/assets-$g.out"
