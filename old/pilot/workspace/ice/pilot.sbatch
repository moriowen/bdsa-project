#!/bin/bash -l
#SBATCH --job-name=kv-pilot-v3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
# ICE chooses the partition/account policy. Do not hard-code a partition.
# Four hours is a job limit, not a predicted or guaranteed completion time.
set -euo pipefail
# shellcheck source=common.sh
source "${BDSA_PROJECT_ROOT:?Use ice/submit_pilot.sh --submit}/ice/common.sh"
bdsa_load_modules
bdsa_require_python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
srun --ntasks=1 --kill-on-bad-exit=1 "$BDSA_PYTHON" "$BDSA_PROJECT_ROOT/ice/run_batch.py" \
    --model-path "$BDSA_MODEL_PATH" \
    --output-dir "$BDSA_PROJECT_ROOT/runs/ice_${SLURM_JOB_ID:?}"
