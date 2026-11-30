#!/bin/bash
# CPU job: native Conda env (vLLM + the experiment stack) and every model the GPU jobs need,
# downloaded here because GPU jobs run offline. Same approach as the NYC project.
set -euo pipefail
project_root=${1:?project root}
source "$project_root/hpc/config.env"
mkdir -p "$P6_ROOT/env/tmp" "$P6_ROOT/env/conda_pkgs" "$P6_ROOT/env/cache" "$P6_ROOT/models" "$HF_HOME_DIR"
exec 9>"$P6_ROOT/env/.install.lock"
flock -n 9 || { echo 'Another installer is running'; exit 1; }
export TMPDIR="$P6_ROOT/env/tmp" CONDA_PKGS_DIRS="$P6_ROOT/env/conda_pkgs" XDG_CACHE_HOME="$P6_ROOT/env/cache"
export HF_HOME="$HF_HOME_DIR" PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MODEL_ID MODEL_DIR BERT_ID BERT_CKPT
# plain HTTPS downloads: the Xet protocol 404s on redirected repo names
export HF_HUB_DISABLE_XET=1
unset PYTHONPATH PYTHONHOME
[[ -x "$CONDA_ROOT/bin/conda" ]]
source "$CONDA_ROOT/etc/profile.d/conda.sh"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
    conda create --yes --prefix "$ENV_PREFIX" --override-channels --channel conda-forge python=3.11 pip
fi
conda activate "$ENV_PREFIX"
python -c 'import sys; assert sys.version_info[:2] == (3, 11); print("PYTHON", sys.version)'
# pinned to the versions vLLM 0.8.5 was released against (an unpinned install pulls transformers 5)
python -m pip install "vllm==$VLLM_VERSION" "transformers==4.51.3" "huggingface_hub>=0.30,<1.0" \
    "sentence-transformers==4.1.0" scikit-learn scipy pandas pyyaml matplotlib tabulate
python "$project_root/hpc/setup_check.py" versions
python "$project_root/hpc/setup_check.py" download
du -sh "$MODEL_DIR" "$HF_HOME_DIR"
activation=$P6_ROOT/env/activate.sh
{
    printf '#!/bin/bash\n'
    printf 'export PYTHONNOUSERSITE=1\n'
    printf 'unset PYTHONPATH PYTHONHOME\n'
    printf 'export HF_HOME=%q\n' "$HF_HOME_DIR"
    printf 'export BERT_CKPT=%q\n' "$BERT_CKPT"
    printf 'source %q\n' "$CONDA_ROOT/etc/profile.d/conda.sh"
    printf 'conda activate %q\n' "$ENV_PREFIX"
} > "$activation.tmp"
mv "$activation.tmp" "$activation"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python "$project_root/hpc/setup_check.py" offline
python "$project_root/repro/label_vllm.py" --fake --tag setup_test --limit 300 --no-smoke > /dev/null
python "$project_root/hpc/setup_check.py" ready "$P6_ROOT/env/env_ready.json"
echo 'SETUP_COMPLETE'
