#!/bin/bash -l
# Experiment 4: evidence swap for the 20 candidate cases, one process per method, one GPU.
#   cd <workspace> && sbatch --export=ALL,EXP_ID=<id> swap/swap.sbatch
# Any supported GPU. Conditions are compared within one job; each identity run records whether it
# reproduces the stored A100 answer (A100 40GB matched 92/92 in Experiment 2, L40S 90/92).
#SBATCH -J exp4-swap
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB|L40S|A40|H100|H200
#SBATCH -t 1:00:00
#SBATCH -o swap/logs/%x-%j.out
set -euo pipefail
: "${EXP_ID:?set EXP_ID}"
WS="${SLURM_SUBMIT_DIR:?}"
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"
MODEL="$LOCAL/llama3-8b-instruct"
trap 'rm -rf "$LOCAL"' EXIT
echo "node $(hostname) job $SLURM_JOB_ID start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [ "$CC" = "9.0" ]; then export PYTHONPATH="$HOME/bdsa-sm90${PYTHONPATH:+:$PYTHONPATH}"; fi
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$WS/sweep/fetch_weights.py" --dest "$MODEL"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$WS"
code=0
for METHOD in ${METHODS:-snapkv pyramidkv adakv headkv}; do
  "$BDSA_VENV/bin/python" swap/swap_runner.py --method "$METHOD" --model-path "$MODEL" \
      --output-dir "$HOME/bdsa-runs/$EXP_ID" || code=1
done
echo "done $(date -u +%FT%TZ) code=$code"
exit $code
