#!/usr/bin/env bash
# Default action only validates files. Explicit options submit Slurm jobs.
set -euo pipefail
bdsa_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bdsa_action="${1:---check}"
if (( $# > 1 )); then
    printf '%s\n' 'Usage: bash ice/submit_pilot.sh [--check|--setup|--download-model|--submit]' >&2
    exit 2
fi
case "$bdsa_action" in
    --check|--setup|--download-model|--submit) ;;
    *) printf '%s\n' 'Only --check, --setup, --download-model, and --submit are supported. Main evaluation is not implemented.' >&2; exit 2 ;;
esac
bdsa_check_python="${BDSA_CHECK_PYTHON:-python3}"
"$bdsa_check_python" "$bdsa_root/run_pilot.py" --config "$bdsa_root/ice/pilot_config.json" --method headkv --validate-only
if [[ "$bdsa_action" == --check ]]; then
    printf '%s\n' 'Files validated. No installation, model loading, GPU allocation, or submission occurred.'
    exit 0
fi
[[ $(uname -s) == Linux ]] || { printf '%s\n' 'Submit from ICE, not from this Mac.' >&2; exit 2; }
command -v sbatch >/dev/null || { printf '%s\n' 'Slurm sbatch is unavailable.' >&2; exit 2; }
export BDSA_PROJECT_ROOT="$bdsa_root"
export BDSA_VENV="${BDSA_VENV:-$bdsa_root/.venv-ice}"
export BDSA_MODEL_PATH="${BDSA_MODEL_PATH:-$bdsa_root/models/llama3-8b-instruct}"
case "$bdsa_action" in
    --setup) bdsa_script=setup_env.sbatch ;;
    --download-model) bdsa_script=prepare_model.sbatch ;;
    --submit)
        [[ -x "$BDSA_VENV/bin/python" && -f "$BDSA_MODEL_PATH/model.safetensors.index.json" ]] || {
            printf '%s\n' 'Complete environment setup and model download on ICE before submitting the pilot.' >&2
            exit 2
        }
        bdsa_script=pilot.sbatch ;;
esac
mkdir -p "$bdsa_root/ice/logs"
sbatch --parsable --export=ALL --chdir="$bdsa_root" \
    --output="$bdsa_root/ice/logs/%x-%j.out" --error="$bdsa_root/ice/logs/%x-%j.err" \
    "$bdsa_root/ice/$bdsa_script"
