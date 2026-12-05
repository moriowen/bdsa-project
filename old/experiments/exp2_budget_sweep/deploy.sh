#!/bin/bash
# Mac -> ICE. Copies the frozen workspace and this folder to ~/bdsa/<workspace name>.
#   experiments/exp2_budget_sweep/deploy.sh push            # code and inputs
#   experiments/exp2_budget_sweep/deploy.sh pull <EXP_ID>   # results without traces
set -euo pipefail
cd "$(dirname "$0")/../.."
ICE_USER="${ICE_USER:-amohite8}"
H="$ICE_USER@login-ice.pace.gatech.edu"
WS_NAME="${WS_NAME:-exp2_ws}"
case "${1:?push|pull}" in
  push)
    # The repo's Factory copy omits data files; ice_setup.sh restores them from Git on ICE. P keeps them.
    rsync -az --delete --filter 'P vendor/KVCache-Factory/**' --exclude '.venv' --exclude 'runs/' --exclude '__pycache__' --exclude 'vendor/KVCache-Factory/.git' \
      --exclude 'sweep/' --exclude 'serve/' --exclude 'swap/' --exclude 'stress/' --exclude 'ext/' main/workspace/ "$H:bdsa/$WS_NAME/"
    rsync -az --exclude '__pycache__' --exclude 'results/' --exclude 'logs/' \
      experiments/exp2_budget_sweep/ "$H:bdsa/$WS_NAME/sweep/"
    rsync -az --exclude '__pycache__' --exclude 'results/' --exclude 'logs/' \
      experiments/exp5_serving/ "$H:bdsa/$WS_NAME/serve/"
    rsync -az --exclude '__pycache__' --exclude 'results/' --exclude 'logs/' \
      experiments/exp4_evidence_swap/ "$H:bdsa/$WS_NAME/swap/"
    rsync -az --exclude '__pycache__' --exclude 'results/' --exclude 'logs/' --exclude 'inputs/' \
      experiments/exp3_stress/ "$H:bdsa/$WS_NAME/stress/"
    rsync -az --exclude '__pycache__' --exclude 'results/' --exclude 'logs/' --exclude 'inputs/' \
      experiments/exp6_9_extensions/ "$H:bdsa/$WS_NAME/ext/"
    ssh "$H" "mkdir -p bdsa/$WS_NAME/ext/logs bdsa/$WS_NAME/sweep/logs bdsa/$WS_NAME/serve/logs bdsa/$WS_NAME/swap/logs bdsa/$WS_NAME/stress/logs" ;;
  pull)
    EXP_ID="${2:?EXP_ID}"
    # Raw rows stay outside the checkout (repo rule); export_compact.py writes the committed summary.
    LOCAL="${LOCAL_RUNS:-../bdsa-runs-local}/$EXP_ID"
    mkdir -p "$LOCAL"
    rsync -az --exclude 'traces/' "$H:bdsa-runs/$EXP_ID/" "$LOCAL/"
    rsync -az "$H:bdsa/$WS_NAME/sweep/logs/" "$LOCAL/slurm_logs/" ;;
  pull5)
    EXP_ID="${2:?EXP_ID}"
    LOCAL="${LOCAL_RUNS:-../bdsa-runs-local}/$EXP_ID"
    mkdir -p "$LOCAL"
    rsync -az "$H:bdsa-runs/$EXP_ID/" "$LOCAL/"
    rsync -az "$H:bdsa/$WS_NAME/serve/logs/" "$LOCAL/slurm_logs/" ;;
  pull3)
    EXP_ID="${2:?EXP_ID}"
    LOCAL="${LOCAL_RUNS:-../bdsa-runs-local}/$EXP_ID"
    mkdir -p "$LOCAL"
    rsync -az "$H:bdsa-runs/$EXP_ID/" "$LOCAL/"
    IN="${STRESS_INPUTS:-inputs}"
    rsync -az "$H:bdsa/$WS_NAME/stress/$IN/targets.jsonl" "$H:bdsa/$WS_NAME/stress/$IN/manifest.json" "$LOCAL/"
    rsync -az "$H:bdsa/$WS_NAME/stress/logs/" "$LOCAL/slurm_logs/" ;;
  pullx)
    EXP_ID="${2:?EXP_ID}"
    LOCAL="${LOCAL_RUNS:-../bdsa-runs-local}/$EXP_ID"
    mkdir -p "$LOCAL"
    rsync -az "$H:bdsa-runs/$EXP_ID/" "$LOCAL/"
    rsync -az "$H:bdsa/$WS_NAME/ext/inputs/targets.jsonl" "$H:bdsa/$WS_NAME/ext/inputs/manifest.json" "$H:bdsa/$WS_NAME/ext/inputs/plan_*.json" "$LOCAL/"
    rsync -az "$H:bdsa/$WS_NAME/ext/logs/" "$LOCAL/slurm_logs/" ;;
esac
