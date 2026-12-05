#!/bin/bash -l
# Experiment F evidence swap at 16 MiB. From ~/bdsa-expF:
#   sbatch --export=ALL,SETS="multinews:expF_multinews_20261202:multi_news" -t 1:30:00 expF/swap/swap_expF.sbatch
# SETS = space-separated <name>:<run id>:<config suffix>; cases expF/swap/cases_<name>.json; config expF/config_<suffix>.json (the run's own config)
# Optional: RUNNER=margin_runner.py (default swap_runner.py); EXTRA="--random-seeds 15 --first-seed 6"; OUT=<out subfolder> (default <name>)
#SBATCH -J expF-swap
#SBATCH -p ice-gpu,coc-gpu
#SBATCH -N1 -c 4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=A100-80GB|A100-40GB
#SBATCH -o expF/logs/%x-%j.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?}"; export BDSA_WS="$ROOT/workspace"; : "${SETS:?}"
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
LOCAL="${TMPDIR:-/tmp}/$USER-$SLURM_JOB_ID"; MODEL="$LOCAL/llama3-8b-instruct"
trap 'rm -rf "$LOCAL"' EXIT
echo "node $(hostname) job $SLURM_JOB_ID start $(date -u +%FT%TZ) sets $SETS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
HF_HOME="$LOCAL/hf" "$BDSA_VENV/bin/python" "$ROOT/expF/fetch_weights.py" --dest "$MODEL"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$BDSA_WS"
for S in $SETS; do NAME="${S%%:*}"; REST="${S#*:}"; RUN="${REST%%:*}"; CFG="$ROOT/expF/config_${REST#*:}.json"; CASES="$ROOT/expF/swap/cases_$NAME.json"
  for M in snapkv pyramidkv adakv headkv; do
    python3 -c "import json,sys;sys.exit(0 if any(c['method']=='$M' for c in json.load(open('$CASES'))['cases']) else 1)" || continue
    echo "== $NAME $M $(date -u +%FT%TZ)"
    "$BDSA_VENV/bin/python" "$ROOT/expF/swap/${RUNNER:-swap_runner.py}" --method "$M" --model-path "$MODEL" \
      --config "$CFG" --run-dir "$BDSA_WS/runs/$RUN" ${EXTRA:-} \
      --cases "$CASES" --out "$ROOT/expF/swap/out/${OUT:-$NAME}/$M.jsonl" || echo "SWAP FAILED $NAME $M"
  done
done
echo "done $(date -u +%FT%TZ)"
