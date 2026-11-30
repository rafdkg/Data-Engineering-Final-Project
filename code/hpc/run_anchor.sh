#!/bin/bash
# Add the AnchorAL (LR proxy) runs to the pipeline that is already submitted. CPU only.
#   bash hpc/run_anchor.sh <account> <prep_label job id> <main experiment array job id>
# e.g. bash hpc/run_anchor.sh cs_gy_6643-2026fa 45023 45024
# The AnchorAL array waits for the Qwen labels and embeddings (prep_label); a new summary waits for
# both arrays.
set -euo pipefail
account=${1:?slurm account}
prep=${2:?prep_label job id}
main=${3:?main experiment array job id}
cd "$(dirname "$0")/.."
source hpc/config.env
queued() { squeue -h -j "$1" 2>/dev/null | grep -q .; }
dep=""
if queued "$prep"; then
    dep="--dependency=afterok:$prep"
else
    for t in toxic_conv jigsaw_threat jigsaw_severe lts_shark; do
        f=$(ls Data-Engineering-Final-Project-*/data/$t/labels_llm_${TAG}.npy 2>/dev/null || true)
        [[ -n "$f" ]] || { echo "prep job $prep is not queued and labels for $t are missing: check logs/prep-label-$prep.*"; exit 1; }
    done
    [[ -f repro/results/embed_timing.json ]] || { echo "embeddings missing: check logs/prep-label-$prep.*"; exit 1; }
fi
a=$(bash hpc/submit.sh "$account" hpc/exp_anchor_cpu.sbatch $dep)
sdep="afterany:$a"
if queued "$main"; then sdep="$sdep:$main"; fi
m=$(bash hpc/submit.sh "$account" hpc/summary_cpu.sbatch "--dependency=$sdep")
printf 'SUBMITTED anchoral=%s summary=%s\n' "$a" "$m"
