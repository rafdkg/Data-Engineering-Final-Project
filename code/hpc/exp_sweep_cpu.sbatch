#!/bin/bash
#SBATCH --job-name=p6-sweep-cpu
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-39
#SBATCH --requeue
#SBATCH --export=ALL
#SBATCH --open-mode=append
#SBATCH --output=logs/sweep-cpu-%A_%a.out
#SBATCH --error=logs/sweep-cpu-%A_%a.err
# Sensitivity curves for QSB's design values, on QSB-Synth (the sampler of QSB-Switch's F1 mode) with an LR proxy.
# One value changes at a time; all 9 settings, budgets 500 and 2,000, gold labels then Qwen labels.
# Tasks 0-19: curve "clusters" (n_clusters 5 10 20 30 50 75 100 150 200 300, seed cap 3 as designed), split by
#   dataset because k-means with 300 clusters on Jigsaw takes minutes: seed = i mod 5, dataset = i / 5.
# Tasks 20-39: j = i - 20, seed = j mod 5, curve = j / 5:
#   0 seeds_cap3    seed_frac 0 .025 .05 .075 .1 .15 .2 .3 .4 .5           (seed cap 3, as designed)
#   1 seeds_nocap   seed_frac 0 .025 .05 .075 .1 .15 .2 .3 .4 .5           (no per-cluster cap)
#   2 random        random_frac 0 .05 .1 .15 .2 .3 .4 .5 .7 1.0
#   3 cap           seed_cap 1 2 3 5 10 20 100000 (= none)
# Results go to results/sweep_<cond>_<curve>/, kept out of the main tables. Finished files are skipped on requeue.
set -euo pipefail
export SLURM_EXPORT_ENV=ALL
cd "${SLURM_SUBMIT_DIR:?submit from the p6 directory}"
source hpc/config.env
source "$P6_ROOT/env/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
TMPDIR=$(mktemp -d "/tmp/p6-$(id -un)-XXXXXX")
export TMPDIR
i=${SLURM_ARRAY_TASK_ID:?array job}
seed=$((i % 5))
tasks=()
if (( i < 20 )); then
  curve=clusters
  datasets=(toxic_conv jigsaw_threat jigsaw_severe lts_shark)
  tasks=(--tasks "${datasets[$((i / 5))]}")
  methods=$(for v in 5 10 20 30 50 75 100 150 200 300; do echo -n "sweep:n_clusters=$v "; done)
else
  j=$((i - 20))
  case $((j / 5)) in
    0) curve=seeds_cap3;  methods=$(for v in 0 0.025 0.05 0.075 0.1 0.15 0.2 0.3 0.4 0.5; do echo -n "sweep:seed_frac=$v "; done) ;;
    1) curve=seeds_nocap; methods=$(for v in 0 0.025 0.05 0.075 0.1 0.15 0.2 0.3 0.4 0.5; do echo -n "sweep:seed_frac=$v,seed_cap=100000 "; done) ;;
    2) curve=random;      methods=$(for v in 0 0.05 0.1 0.15 0.2 0.3 0.4 0.5 0.7 1.0; do echo -n "sweep:random_frac=$v "; done) ;;
    3) curve=cap;         methods=$(for v in 1 2 3 5 10 20 100000; do echo -n "sweep:seed_cap=$v "; done) ;;
  esac
fi
ls Data-Engineering-Final-Project-*/data/lts_shark/synth_emb_${TAG}.npy > /dev/null || { echo "LLM assets missing"; exit 1; }
echo "SWEEP_STARTED task=$i seed=$seed curve=$curve ${tasks[*]:-} node=${SLURMD_NODENAME:-unknown} restart=${SLURM_RESTART_COUNT:-0}"
# gold then Qwen labels, one after the other, so only this task writes this table's new k-means caches
for labeler in reference llm; do
  cond=$([ "$labeler" = reference ] && echo gold || echo llm)
  # shellcheck disable=SC2086
  python -u repro/run_repro.py --seeds "$seed" --labeler "$labeler" --llm-tag "$TAG" --tag "sweep_${cond}_${curve}" \
      ${tasks[@]+"${tasks[@]}"} --methods $methods --budgets 500 2000
done
echo "SWEEP_DONE task=$i"
