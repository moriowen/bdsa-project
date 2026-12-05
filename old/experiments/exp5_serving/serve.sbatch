#!/bin/bash -l
# Experiment 5. MODE=check: correctness gate, one task per method (array 0-4).
#               MODE=bench: timing, one task per method and prompt length (array 0-9).
#   cd <workspace> && sbatch --array=0-4 --export=ALL,EXP_ID=<id>,MODE=check serve/serve.sbatch
#   cd <workspace> && sbatch --array=0-9 --export=ALL,EXP_ID=<id>,MODE=bench serve/serve.sbatch
#SBATCH -J exp5-serve
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB|A40|L40S|H100|H200
#SBATCH -t 2:00:00
#SBATCH -o serve/logs/%x-%A_%a.out
set -euo pipefail
: "${EXP_ID:?set EXP_ID}" "${MODE:?set MODE}"
WS="${SLURM_SUBMIT_DIR:?}"
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
M=(FullKV snapkv pyramidkv adakv headkv)
LENGTHS=(${LENGTHS:-4096 7680})
i="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$MODE" = check ]; then METHOD="${M[$i]}"; else METHOD="${M[$((i % 5))]}"; LENGTH="${LENGTHS[$((i / 5))]}"; fi
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"
MODEL="$LOCAL/llama3-8b-instruct"
trap 'rm -rf "$LOCAL"' EXIT
echo "node $(hostname) job $SLURM_JOB_ID mode $MODE method $METHOD length ${LENGTH:-} start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm --format=csv,noheader
# sm_90 needs the checked rebuild of the pinned tiny_pkg source (see check_kernel_build in sweep_runner.py).
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [ "$CC" = "9.0" ]; then export PYTHONPATH="$HOME/bdsa-sm90${PYTHONPATH:+:$PYTHONPATH}"; fi
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$WS/sweep/fetch_weights.py" --dest "$MODEL"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$WS"
OUT="$HOME/bdsa-runs/$EXP_ID"
if [ "$MODE" = check ]; then
  "$BDSA_VENV/bin/python" serve/serve_bench.py check --method "$METHOD" --model-path "$MODEL" --output-dir "$OUT"
else
  "$BDSA_VENV/bin/python" serve/serve_bench.py bench --method "$METHOD" --length "$LENGTH" --model-path "$MODEL" \
      --output-dir "$OUT" ${OUTPUTS:+--outputs "$OUTPUTS"} ${MAX_BATCH:+--max-batch "$MAX_BATCH"}
fi
echo "done $(date -u +%FT%TZ)"
