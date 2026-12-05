#!/bin/bash
# Post-processing of one Experiment F run on this machine (no inference). Run from the repository root.
#
#   Stage 1, after the ICE job:   atharva/expF_examples/post_run.sh screen <run id> <bench dir> [<baseline scored_candidates.json>]
#     copies inputs, input maps and answer records from ICE, scores them with the pinned LongBench scorer,
#     writes <bench dir>/scored_candidates.json and a screening sheet for hand labelling.
#   (hand step: write <bench dir>/examples_config.json with labels, evidence and key terms)
#   Stage 2, after labelling:     atharva/expF_examples/post_run.sh analyze <run id> <bench dir>
#     copies the traces of the selected inputs only, writes traces/, figures/ and the swap cases
#     atharva/expF_examples/swap/cases_<name>.json (name = basename of <bench dir>).
#   Stage 3, swap job on ICE:     atharva/expF_examples/post_run.sh swap <run id> <bench dir> <config suffix>
#     uploads the cases file and submits swap_expF.sbatch for them.
#
# Environment: SCORE_PY = a Python with jieba 0.42.1, fuzzywuzzy 0.18.0, rouge 1.0.1, numpy, matplotlib.
# Work files go to $WORK (default: a temporary folder); nothing is written to ICE scratch.
set -euo pipefail
STAGE=$1; RUN=$2; BENCH=${3%/}; NAME=$(basename "$BENCH")
ICE=amohite8@login-ice.pace.gatech.edu; IRUN="bdsa-expF/workspace/runs/$RUN"
PY=${SCORE_PY:-python3}; WORK=${WORK:-$(mktemp -d)}/$RUN; mkdir -p "$WORK"
SSH="ssh -o BatchMode=yes"
case $STAGE in
screen)
  $SSH $ICE "cd $IRUN && tar czf - inputs.jsonl input_maps records preparation.json" | tar xzf - -C "$WORK"
  "$PY" atharva/expF_examples/score_expF.py workspace "$WORK" "$WORK/out"
  cp "$WORK/out/candidates.json" "$BENCH/scored_candidates.json"
  python3 example_level_analysis/four_benchmarks/scripts/screen_candidates.py "$BENCH/scored_candidates.json" "$WORK/screen.md" ${4:+--baseline "$4"}
  echo "screening sheet: $WORK/screen.md (run files in $WORK)";;
analyze)
  [ -f "$WORK/inputs.jsonl" ] || $SSH $ICE "cd $IRUN && tar czf - inputs.jsonl input_maps records preparation.json" | tar xzf - -C "$WORK"
  IDS=$(python3 -c "import json,sys;print(' '.join(e['id'] for e in json.load(open(sys.argv[1]))['examples']))" "$BENCH/examples_config.json")
  $SSH $ICE "cd $IRUN/traces && tar czf - \$(for i in $IDS; do ls -d */\$i.json.gz 2>/dev/null; done)" | (mkdir -p "$WORK/traces" && tar xzf - -C "$WORK/traces")
  "$PY" -I example_level_analysis/four_benchmarks/scripts/analyze_retention.py "$BENCH/examples_config.json" "$WORK/input_maps" "$WORK/traces" "$BENCH"
  "$PY" -I example_level_analysis/four_benchmarks/scripts/prepare_swap_cases.py "$BENCH/examples_config.json" "$WORK" "atharva/expF_examples/swap/cases_$NAME.json";;
swap)
  scp -q -o BatchMode=yes "atharva/expF_examples/swap/cases_$NAME.json" "$ICE:bdsa-expF/expF/swap/"
  $SSH $ICE "cd bdsa-expF && sbatch --export=ALL,SETS=$NAME:$RUN:$4 -t 1:30:00 expF/swap/swap_expF.sbatch";;
*) echo "stage must be screen, analyze or swap" >&2; exit 2;;
esac
