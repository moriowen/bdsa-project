#!/bin/bash -l
#SBATCH --job-name=kv-trace-v1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
# shellcheck source=common.sh
source "${BDSA_PROJECT_ROOT:?}/ice/common.sh"
bdsa_load_modules
bdsa_require_python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
# Keep this ID when resuming; a new independent experiment uses a new ID.
: "${BDSA_EXPERIMENT_ID:?Set an explicit experiment ID before submission}"
[[ "$BDSA_EXPERIMENT_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
baseline_args=()
if [[ -n "${BDSA_BASELINE_RUN:-}" ]]; then
    baseline_args=(--baseline-run-dir "$BDSA_BASELINE_RUN")
fi
srun --ntasks=1 --kill-on-bad-exit=1 "$BDSA_PYTHON" "$BDSA_PROJECT_ROOT/ice/run_experiment.py" \
    --model-path "$BDSA_MODEL_PATH" \
    --output-dir "$BDSA_PROJECT_ROOT/runs/$BDSA_EXPERIMENT_ID" "${baseline_args[@]}"
