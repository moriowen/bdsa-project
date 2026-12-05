#!/bin/bash -l
# Experiment 10 (follow-up questions): array task 0 runs FullKV, snapkv, pyramidkv; task 1 runs adakv, headkv.
# Every method runs all instances on one GPU, so each method's chains and fresh references share that GPU.
#   cd <workspace> && sbatch --export=ALL,EXP_ID=<id> followup/followup.sbatch
#   smoke: sbatch --array=0 -t 0:40:00 --export=ALL,EXP_ID=<id>,LIMIT=2,GROUP=FullKV+snapkv+pyramidkv+adakv+headkv followup/followup.sbatch
#SBATCH -J exp10-followup
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB|A40|L40S|H100|H200
#SBATCH -t 1:30:00
#SBATCH --array=0-1
#SBATCH -o followup/logs/%x-%A_%a.out
set -uo pipefail
: "${EXP_ID:?set EXP_ID}"
WS="${SLURM_SUBMIT_DIR:?}"
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
# GROUP uses "+" between methods, because sbatch --export splits on commas.
GROUP="${GROUP:-}"; GROUP="${GROUP//+/,}"
if [ -z "${GROUP:-}" ]; then
  if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ]; then GROUP=FullKV,snapkv,pyramidkv; else GROUP=adakv,headkv; fi
fi
EXTRA=()
if [ -n "${LIMIT:-}" ]; then EXTRA=(--limit "$LIMIT"); fi
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"
MODEL="$LOCAL/llama3-8b-instruct"
cleanup() { rm -rf "$LOCAL" || true; }
trap cleanup EXIT
echo "node $(hostname) job $SLURM_JOB_ID methods $GROUP limit ${LIMIT:-all} start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [ "$CC" = "9.0" ]; then export PYTHONPATH="$HOME/bdsa-sm90${PYTHONPATH:+:$PYTHONPATH}"; fi
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$WS/sweep/fetch_weights.py" --dest "$MODEL" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$WS"
"$BDSA_VENV/bin/python" followup/followup_runner.py task --model-path "$MODEL" \
    --output-dir "$HOME/bdsa-runs/$EXP_ID" --methods "$GROUP" "${EXTRA[@]}"
code=$?
echo "done $(date -u +%FT%TZ) code=$code"
exit $code
