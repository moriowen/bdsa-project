#!/bin/bash -l
# Experiment B: the 50 Experiment A inputs at 4 MiB and 64 MiB. One array task per budget.
# Submit from the staging root (the folder holding workspace/ and expB/):
#   sbatch expB/expB.sbatch
# Each task: 4 methods x 50 reference answers; 4 MiB also records retention traces.
#SBATCH -J expB-budget
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB
#SBATCH -t 2:30:00
#SBATCH --array=0-1
#SBATCH -o expB/logs/%x-%A_%a.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?}"
WS="$ROOT/workspace"
TAGS=(4mib 64mib)
TAG="${TAGS[${SLURM_ARRAY_TASK_ID:-0}]}"
CFG="$ROOT/expB/config_$TAG.json"
RUN_ID=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['experiment_a']['run_id'])" "$CFG")
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"
MODEL="$LOCAL/llama3-8b-instruct"
trap 'rm -rf "$LOCAL"' EXIT
echo "node $(hostname) job $SLURM_JOB_ID budget $TAG run $RUN_ID start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$ROOT/expB/fetch_weights.py" --dest "$MODEL"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
KINDS=(reference)
[ "$TAG" = "4mib" ] && KINDS+=(trace)
for KIND in "${KINDS[@]}"; do
  for M in snapkv pyramidkv adakv headkv; do
    echo "== $KIND $M $(date -u +%FT%TZ)"
    "$BDSA_VENV/bin/python" "$WS/experiment_a/run_worker.py" --config "$CFG" \
      --source-manifest "$WS/source_manifest_expB.json" --model-path "$MODEL" \
      --run-dir "$WS/runs/$RUN_ID" --method "$M" --kind "$KIND" || echo "WORKER FAILED $KIND $M"
  done
done
echo "done $(date -u +%FT%TZ)"
