#!/bin/bash -l
# Experiments 6 to 9: array task i runs task i of ext/inputs/plan_${PLAN}.json on one GPU.
#   cd <workspace> && sbatch --array=0-<n-1> --export=ALL,EXP_ID=<id>,PLAN=exp7 ext/ext.sbatch
# A100-40GB is left out: H2O scores the full prompt-by-prompt attention matrix (about 17 GB at 8k tokens).
#SBATCH -J ext
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A40|L40S|H100|H200
#SBATCH -t 1:00:00
#SBATCH -o ext/logs/%x-%A_%a.out
set -uo pipefail
: "${EXP_ID:?set EXP_ID}" "${PLAN:?set PLAN}"
WS="${SLURM_SUBMIT_DIR:?}"
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"
MODEL="$LOCAL/llama3-8b-instruct"
cleanup() { rm -rf "$LOCAL" || true; }
trap cleanup EXIT
echo "node $(hostname) job $SLURM_JOB_ID plan $PLAN task ${SLURM_ARRAY_TASK_ID:-0} start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [ "$CC" = "9.0" ]; then export PYTHONPATH="$HOME/bdsa-sm90${PYTHONPATH:+:$PYTHONPATH}"; fi
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$WS/sweep/fetch_weights.py" --dest "$MODEL" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$WS"
"$BDSA_VENV/bin/python" ext/ext_runner.py task --plan "ext/${EXT_INPUTS:-inputs}/plan_${PLAN}.json" \
    --index "${SLURM_ARRAY_TASK_ID:-0}" --model-path "$MODEL" --output-dir "$HOME/bdsa-runs/$EXP_ID"
code=$?
echo "done $(date -u +%FT%TZ) code=$code"
exit $code
