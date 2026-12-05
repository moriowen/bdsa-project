#!/usr/bin/env bash
# Sourced by batch jobs. The submit wrapper supplies the project path explicitly.
set -euo pipefail
: "${BDSA_PROJECT_ROOT:?Use ice/submit_pilot.sh to submit this job.}"
BDSA_VENV="${BDSA_VENV:-$BDSA_PROJECT_ROOT/.venv-ice}"
BDSA_MODEL_PATH="${BDSA_MODEL_PATH:-$BDSA_PROJECT_ROOT/models/llama3-8b-instruct}"
BDSA_PYTHON="$BDSA_VENV/bin/python"
export BDSA_PROJECT_ROOT BDSA_VENV BDSA_MODEL_PATH

bdsa_load_modules() {
    type module >/dev/null 2>&1 || { printf '%s\n' 'ICE module command is unavailable.' >&2; return 2; }
    module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
}

bdsa_require_python() {
    [[ -x "$BDSA_PYTHON" ]] || { printf '%s\n' 'Run --setup and check its successful completion first.' >&2; return 2; }
    "$BDSA_PYTHON" -c 'import platform; assert platform.python_version() == "3.11.9", platform.python_version()'
    export PATH="$BDSA_VENV/bin:$PATH"
}
