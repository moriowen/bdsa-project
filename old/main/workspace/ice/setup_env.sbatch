#!/bin/bash -l
#SBATCH --job-name=kv-env-v3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# CPU allocation only: compile/install dependencies, never load model weights.
set -euo pipefail
# shellcheck source=common.sh
source "${BDSA_PROJECT_ROOT:?Use ice/submit_pilot.sh --setup}/ice/common.sh"
bdsa_load_modules
python3 -c 'import platform; assert platform.python_version() == "3.11.9", platform.python_version()'
if [[ ! -e "$BDSA_VENV" ]]; then
    python3 -m venv "$BDSA_VENV"
fi
bdsa_require_python
export MAX_JOBS=2 NVCC_THREADS=2 TORCH_CUDA_ARCH_LIST=8.0
export PIP_DISABLE_PIP_VERSION_CHECK=1
bdsa_build_dir="$BDSA_PROJECT_ROOT/ice/builds/env_${SLURM_JOB_ID:?}"
mkdir -p "$bdsa_build_dir/wheels"
"$BDSA_PYTHON" -m pip install --upgrade pip==24.3.1
"$BDSA_PYTHON" -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
"$BDSA_PYTHON" -m pip install -r "$BDSA_PROJECT_ROOT/ice/requirements-gpu.txt"
# Upstream selects a release wheel matching Python/PyTorch/ABI when available;
# otherwise it builds from source. Keep the exact FA2 version and record the wheel.
"$BDSA_PYTHON" -m pip wheel --no-cache-dir --no-build-isolation --no-deps \
    --wheel-dir "$bdsa_build_dir/wheels" flash-attn==2.6.3
"$BDSA_PYTHON" -m pip install --no-deps "$bdsa_build_dir"/wheels/flash_attn-*.whl
cp -R "$BDSA_PROJECT_ROOT/vendor/KVCache-Factory/csrc" "$bdsa_build_dir/tiny-src"
(
    cd "$bdsa_build_dir/tiny-src"
    "$BDSA_PYTHON" build.py bdist_wheel --dist-dir "$bdsa_build_dir/wheels"
)
"$BDSA_PYTHON" -m pip install --no-deps "$bdsa_build_dir"/wheels/tiny_pkg-*.whl
"$BDSA_PYTHON" -m pip check
"$BDSA_PYTHON" -m pip freeze --all > "$bdsa_build_dir/installed-packages.txt"
"$BDSA_PYTHON" "$BDSA_PROJECT_ROOT/run_pilot.py" --config "$BDSA_PROJECT_ROOT/ice/pilot_config.json" \
    --method headkv --validate-only
printf '%s\n' 'Environment build finished. GPU/decode validation is still pending.'
