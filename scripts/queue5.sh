#!/bin/bash
# After D2 (approved): D2 test predictions, then D1 with seed 43 and its validation score. Code: src_d3.
cd "$HOME/project2" || exit 1
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=./venv/bin/python
note() { echo "$(date -u '+%F %T')Z $*" >> logs/queue.log; }
waited=0
while true; do
  last=$(tail -n 1 logs/queue.log)
  case "$last" in
    *QUEUE4_DONE*) break ;;
    *STOPPED*) note "queue5 not started: previous queue stopped"; exit 1 ;;
  esac
  sleep 15; waited=$((waited + 15))
  [ $waited -gt 10800 ] && { note "queue5 gave up waiting"; exit 1; }
done
run() { log=$1; shift; note "start $log"; "$@" > "logs/$log.log" 2>&1; rc=$?
  note "end $log exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at $log"; exit $rc; }; }
run d2_test $PY src_d3/predict.py --run results/d2_fewshot3_rw --data data/test.csv --output results/d2_fewshot3_rw/submission.csv
if [ ! -f results/d1_seed43/stats.json ]; then
  $PY scripts/guard_d.py 450 4 smoke_d_stats.json > logs/guard_d1_seed43.log 2>&1 || { note "STOPPED at guard d1_seed43"; exit 4; }
  run d1_seed43 $PY src_d3/train_grpo.py --name d1_seed43 --prompt fewshot3 --seed 43
fi
run d1_seed43_val $PY src_d3/predict.py --run results/d1_seed43 --data data/validation.csv --output results/d1_seed43/val.csv
note "QUEUE5_DONE"
