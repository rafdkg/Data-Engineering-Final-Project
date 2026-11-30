#!/bin/bash
# QSB-Anchor on Burst, CPU only (0 A100-hours): dev tuning on 20NG -> evaluation array -> summary.
#   bash hpc/run_qsbanchor.sh <account>
# Needs the Qwen labels and embeddings from the main pipeline (already in place).
set -euo pipefail
account=${1:?slurm account}
cd "$(dirname "$0")/.."
source hpc/config.env
for t in toxic_conv jigsaw_threat jigsaw_severe lts_shark; do
    f=$(ls Data-Engineering-Final-Project-*/data/$t/labels_llm_${TAG}.npy 2>/dev/null || true)
    [[ -n "$f" ]] || { echo "Qwen labels for $t are missing"; exit 1; }
done
ls Data-Engineering-Final-Project-*/data/20ng_comp/emb_all-MiniLM-L6-v2.npy > /dev/null || { echo "20ng_comp dev data missing: unpack p6_qsbanchor_update.zip"; exit 1; }
d=$(bash hpc/submit.sh "$account" hpc/dev_qsbanchor_cpu.sbatch)
e=$(bash hpc/submit.sh "$account" hpc/exp_qsbanchor_cpu.sbatch "--dependency=afterok:$d")
m=$(bash hpc/submit.sh "$account" hpc/summary_cpu.sbatch "--dependency=afterany:$e")
printf 'SUBMITTED dev=%s qsb_anchor=%s summary=%s\n' "$d" "$e" "$m"
echo "watch: squeue -u $USER ; tail -n 40 logs/qa-dev-$d.out"
