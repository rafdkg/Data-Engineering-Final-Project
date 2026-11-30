#!/bin/bash
# Sourced by every GPU job: activate the env, run offline, node-local temp space, A100 batch sizes.
source hpc/config.env
[[ -f "$P6_ROOT/env/env_ready.json" ]] || { echo "run hpc/setup_cpu.sbatch first"; exit 1; }
source "$P6_ROOT/env/activate.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export LTS_MAX_TOKENS=65536 LTS_TRAIN_MICRO_TOKENS=16384
TMPDIR=$(mktemp -d "/tmp/p6-$(id -un)-XXXXXX")
export TMPDIR
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
