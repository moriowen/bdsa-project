#!/bin/bash -l
#SBATCH --job-name=kv-expa-128
#SBATCH --partition=coc-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=A100-80GB&cuda13
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
source "${BDSA_PROJECT_ROOT:?}/ice/common.sh"
bdsa_load_modules
bdsa_require_python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
: "${BDSA_EXPERIMENT_ID:?}"
[[ "$BDSA_EXPERIMENT_ID" =~ ^expA_128_[a-zA-Z0-9_-]+$ ]] || exit 2
srun --ntasks=1 --kill-on-bad-exit=1 "$BDSA_PYTHON" "$BDSA_PROJECT_ROOT/experiment_a/run_batch.py" \
  --model-path "$BDSA_MODEL_PATH" --data-dir "$BDSA_PROJECT_ROOT/data" \
  --run-dir "$BDSA_PROJECT_ROOT/runs/$BDSA_EXPERIMENT_ID" \
  --score-python "$BDSA_PROJECT_ROOT/.venv-score/bin/python"
