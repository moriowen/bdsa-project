#!/bin/bash -l
# C1: evidence swap at 4 MiB, human evidence (Qasper, HotpotQA). Submit from the staging root:
#   sbatch expB/swap/swap.sbatch
#SBATCH -J expC-swap
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB|A40|L40S
#SBATCH -t 2:00:00
#SBATCH -o expB/logs/%x-%j.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?}"
export BDSA_WS="$ROOT/workspace"
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"; MODEL="$LOCAL/llama3-8b-instruct"
trap 'rm -rf "$LOCAL"' EXIT
echo "node $(hostname) job $SLURM_JOB_ID start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$ROOT/expB/fetch_weights.py" --dest "$MODEL"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$BDSA_WS"
OUT="$HOME/bdsa-runs/expC_swap_20261129"
for M in ${METHODS:-snapkv pyramidkv adakv headkv}; do
  "$BDSA_VENV/bin/python" "$ROOT/expB/swap/swap_runner.py" --method "$M" --model-path "$MODEL" \
    --config "$ROOT/expB/config_4mib.json" --run-dir "$BDSA_WS/runs/expB_budget_20261129_4mib" \
    --cases "$ROOT/expB/swap/cases.json" --out "$OUT/$M.jsonl"
done
echo "done $(date -u +%FT%TZ)"
