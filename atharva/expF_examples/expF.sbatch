#!/bin/bash -l
# Experiment F: example-level analysis inputs for HotpotQA, Qasper, MultiNews, LCC at 16 MiB.
# Same frozen Experiment A worker and settings. FullKV reference + 4 compressed methods with traces.
# Submit from ~/bdsa-expF:  sbatch expF/expF.sbatch
#SBATCH -J expF-examples
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB
#SBATCH -t 6:00:00
#SBATCH -o expF/logs/%x-%j.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?}"
WS="$ROOT/workspace"
CFG="$ROOT/expF/config_16mib.json"
RUN_ID=expF_examples_20261202
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"
MODEL="$LOCAL/llama3-8b-instruct"
trap 'rm -rf "$LOCAL"' EXIT
echo "node $(hostname) job $SLURM_JOB_ID run $RUN_ID start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$ROOT/expF/fetch_weights.py" --dest "$MODEL"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run() { echo "== $1 $2 $(date -u +%FT%TZ)"
  "$BDSA_VENV/bin/python" "$WS/experiment_a/run_worker.py" --config "$CFG" \
    --source-manifest "$WS/source_manifest_expB.json" --model-path "$MODEL" \
    --run-dir "$WS/runs/$RUN_ID" --method "$2" --kind "$1" || echo "WORKER FAILED $1 $2"; }
run reference FullKV
for M in snapkv pyramidkv adakv headkv; do run trace "$M"; done
echo "done $(date -u +%FT%TZ)"
