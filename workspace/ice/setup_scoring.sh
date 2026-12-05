#!/bin/bash -l
set -euo pipefail
: "${BDSA_PROJECT_ROOT:?}"
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
if [[ ! -x "$BDSA_PROJECT_ROOT/.venv-score/bin/python" ]]; then
  python3 -m venv "$BDSA_PROJECT_ROOT/.venv-score"
fi
"$BDSA_PROJECT_ROOT/.venv-score/bin/python" -m pip install --disable-pip-version-check \
  'rouge==1.0.1' 'jieba==0.42.1' 'fuzzywuzzy==0.18.0' 'six==1.17.0'
"$BDSA_PROJECT_ROOT/.venv-score/bin/python" -m pip freeze > "$BDSA_PROJECT_ROOT/ice/deployments/scoring_requirements.txt"
