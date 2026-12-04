#!/bin/bash
# Last stage (approved overnight): once queue6 has ended in any way, make D1-seed-43 test predictions and run the
# robustness checks on every finished model. Each step is skipped if its input is missing; failures don't stop the rest.
cd "$HOME/project2" || exit 1
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=./venv/bin/python
note() { echo "$(date -u '+%F %T')Z $*" >> logs/queue.log; }
waited=0
while true; do
  last=$(tail -n 1 logs/queue.log)
  case "$last" in
    *QUEUE6_DONE*|*STOPPED*|*"not started"*|*"gave up"*) break ;;
  esac
  sleep 20; waited=$((waited + 20))
  [ $waited -gt 14400 ] && { note "queue7 gave up waiting"; exit 1; }
done
sleep 5
while pgrep -f "src_rb/robust.py" > /dev/null; do sleep 20; done   # never two generation jobs at once
note "start queue7 (after: $last)"
try() { log=$1; shift; note "start $log"; "$@" > "logs/$log.log" 2>&1; note "end $log exit=$?"; }
[ -f results/d1_seed43/stats.json ] && [ ! -f results/d1_seed43/submission.csv ] && \
  try d1_seed43_test $PY src_d3/predict.py --run results/d1_seed43 --data data/test.csv --output results/d1_seed43/submission.csv
[ -f results/e1_fade/stats.json ]      && try robust_e1     $PY src_rb/robust.py results/e1_fade plain e1
[ -f results/d1_seed43/stats.json ]    && try robust_d1s43  $PY src_rb/robust.py results/d1_seed43 fewshot3 d1_seed43
[ -f results/d2_fewshot3_rw/stats.json ] && try robust_d2   $PY src_rb/robust.py results/d2_fewshot3_rw fewshot3 d2
note "QUEUE7_DONE"
