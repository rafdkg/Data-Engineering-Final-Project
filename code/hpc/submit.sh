#!/bin/bash
# sbatch with the OOD-inherited scheduler overrides cleared (they held jobs in the NYC project).
#   bash hpc/submit.sh <account> <sbatch file> [extra sbatch options]
set -euo pipefail
account=${1:?slurm account}
script=${2:?sbatch file}
shift 2
unset SLURM_GET_USER_ENV SBATCH_GET_USER_ENV SBATCH_EXPORT
export SLURM_EXPORT_ENV=ALL
mkdir -p logs
sb=$(command -v sbatch || echo /opt/slurm/bin/sbatch)
"$sb" --parsable --export=ALL --account="$account" "$@" "$script"
