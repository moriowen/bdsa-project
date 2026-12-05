#!/bin/bash -l
#SBATCH --job-name=kv-env-fix-v3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
# One-time repair for Ninja 1.11.1.1's invalid WHEEL metadata (upstream issue 256).
# FA2 and tiny CUDA binaries from env_6747165 remain unchanged.
set -euo pipefail
# shellcheck source=common.sh
source "${BDSA_PROJECT_ROOT:?}/ice/common.sh"
bdsa_load_modules
bdsa_require_python
"$BDSA_PYTHON" -m pip install --no-deps --only-binary=:all: --upgrade ninja==1.11.1.3
"$BDSA_PYTHON" -m pip check
bdsa_record_dir="$BDSA_PROJECT_ROOT/ice/builds/repair_${SLURM_JOB_ID:?}"
mkdir -p "$bdsa_record_dir"
"$BDSA_PYTHON" -m pip freeze --all > "$bdsa_record_dir/installed-packages.txt"
"$BDSA_PYTHON" "$BDSA_PROJECT_ROOT/run_pilot.py" --config "$BDSA_PROJECT_ROOT/ice/pilot_config.json" --method headkv --validate-only
printf '%s\n' 'Environment dependency checks passed. GPU validation remains pending.'
