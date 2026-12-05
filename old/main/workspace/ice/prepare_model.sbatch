#!/bin/bash -l
#SBATCH --job-name=kv-model-v3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
# Downloads the already approved model on ICE; no inference and no GPU request.
set -euo pipefail
# shellcheck source=common.sh
source "${BDSA_PROJECT_ROOT:?Use ice/submit_pilot.sh --download-model}/ice/common.sh"
bdsa_load_modules
bdsa_require_python
# Use the user's ordinary HF credential store. Never print or embed credentials.
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
"$BDSA_PYTHON" "$BDSA_PROJECT_ROOT/prepare_weights.py" --download --model-dir "$BDSA_MODEL_PATH"
