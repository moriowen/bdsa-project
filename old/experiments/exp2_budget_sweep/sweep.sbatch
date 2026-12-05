#!/bin/bash -l
# Experiment 2: one array task per budget level; every task runs all five methods on one GPU.
#   cd <workspace> && sbatch --export=ALL,EXP_ID=<id> sweep/sweep.sbatch
# Optional: LEVELS (default "50 25 10 5 2.5 1"), IDS (smoke subset, colon-separated: sbatch --export splits commas), METHODS (colon-separated), SKIP_REPEATS=1.
#SBATCH -J exp2-sweep
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB|A40|L40S|H100|H200
#SBATCH -t 1:45:00
#SBATCH --array=0-5
#SBATCH -o sweep/logs/%x-%A_%a.out
set -euo pipefail
: "${EXP_ID:?set EXP_ID}"
WS="${SLURM_SUBMIT_DIR:?}"
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
read -ra L <<< "${LEVELS:-50 25 10 5 2.5 1}"
LEVEL="${L[${SLURM_ARRAY_TASK_ID:-0}]}"
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"
MODEL="$LOCAL/llama3-8b-instruct"
trap 'rm -rf "$LOCAL"' EXIT
echo "node $(hostname) job $SLURM_JOB_ID level $LEVEL start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# sm_90 needs the checked rebuild of the pinned tiny_pkg source (see check_kernel_build in sweep_runner.py).
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [ "$CC" = "9.0" ]; then export PYTHONPATH="$HOME/bdsa-sm90${PYTHONPATH:+:$PYTHONPATH}"; fi
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$WS/sweep/fetch_weights.py" --dest "$MODEL"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
extra=()
[ -n "${IDS:-}" ] && extra+=(--ids "${IDS//:/,}")
[ -n "${METHODS:-}" ] && extra+=(--methods "${METHODS//:/,}")
[ -n "${SKIP_REPEATS:-}" ] && extra+=(--skip-repeats)
cd "$WS"
"$BDSA_VENV/bin/python" sweep/sweep_runner.py task --level "$LEVEL" --model-path "$MODEL" \
    --output-dir "$HOME/bdsa-runs/$EXP_ID" "${extra[@]}"
echo "done $(date -u +%FT%TZ)"
