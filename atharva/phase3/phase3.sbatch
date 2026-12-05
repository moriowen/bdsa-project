#!/bin/bash -l
# Phase III: delete / demote / gated on the 50 Experiment A inputs at 16 MiB (simulated 2-bit).
# Submit from the staging root: sbatch expB/phase3/phase3.sbatch
#SBATCH -J phase3-covkv
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB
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
"$BDSA_VENV/bin/python" "$ROOT/expB/phase3/covkv_runner.py" --model-path "$MODEL" \
  --run-dir "$BDSA_WS/runs/expA_ref" --out "$HOME/bdsa-runs/phase3_covkv_20261129/results.jsonl" \
  --modes "${MODES:-delete,demote,gated}"
echo "done $(date -u +%FT%TZ)"
