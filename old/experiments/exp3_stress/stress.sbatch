#!/bin/bash -l
# Experiment 3: array task i runs cell i/2 for method group i%2 (A: FullKV snapkv pyramidkv; B: adakv headkv),
# all three levels, on one GPU. Short tasks start sooner through backfill.
#   cd <workspace> && sbatch --export=ALL,EXP_ID=<id> stress/stress.sbatch
#SBATCH -J exp3-stress
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB|A40|L40S|H100|H200
#SBATCH -t 0:45:00
#SBATCH --array=0-23
# v2: STRESS_INPUTS=inputs_v2 and --array=0-11
#SBATCH -o stress/logs/%x-%A_%a.out
set -uo pipefail
: "${EXP_ID:?set EXP_ID}"
WS="${SLURM_SUBMIT_DIR:?}"
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
CELL=$("$BDSA_VENV/bin/python" -c "import json,sys;print(json.load(open('$WS/stress/${STRESS_INPUTS:-inputs}/manifest.json'))['cells'][int(sys.argv[1])//2]['cell'])" "${SLURM_ARRAY_TASK_ID:-0}")
if [ $(( ${SLURM_ARRAY_TASK_ID:-0} % 2 )) -eq 0 ]; then GROUP=FullKV,snapkv,pyramidkv; else GROUP=adakv,headkv; fi
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"
MODEL="$LOCAL/llama3-8b-instruct"
cleanup() { rm -rf "$LOCAL" || true; }
trap cleanup EXIT
echo "node $(hostname) job $SLURM_JOB_ID cell $CELL methods $GROUP start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
if [ "$CC" = "9.0" ]; then export PYTHONPATH="$HOME/bdsa-sm90${PYTHONPATH:+:$PYTHONPATH}"; fi
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$WS/sweep/fetch_weights.py" --dest "$MODEL" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$WS"
"$BDSA_VENV/bin/python" stress/stress_runner.py task --cell "$CELL" --model-path "$MODEL" \
    --output-dir "$HOME/bdsa-runs/$EXP_ID" --methods "$GROUP"
code=$?
echo "done $(date -u +%FT%TZ) code=$code"
exit $code
