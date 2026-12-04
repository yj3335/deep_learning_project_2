#!/bin/bash
# E1 (fade the worked examples 8 -> 2 -> 0 over 300 steps, then 150 plain steps; plain inference prompt), after queue5.
cd "$HOME/project2" || exit 1
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=./venv/bin/python
note() { echo "$(date -u '+%F %T')Z $*" >> logs/queue.log; }
waited=0
while true; do
  last=$(tail -n 1 logs/queue.log)
  case "$last" in
    *QUEUE5_DONE*) break ;;
    *STOPPED*) note "queue6 not started: previous queue stopped"; exit 1 ;;
  esac
  sleep 15; waited=$((waited + 15))
  [ $waited -gt 14400 ] && { note "queue6 gave up waiting"; exit 1; }
done
run() { log=$1; shift; note "start $log"; "$@" > "logs/$log.log" 2>&1; rc=$?
  note "end $log exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at $log"; exit $rc; }; }
if [ ! -f results/smoke_e.done ]; then
  run smoke_e bash -c "set -e
    $PY src_e1/train_grpo.py --name smoke_e --fade_steps 4 --steps 6 --eval_every 3
    test -s results/smoke_e/fade_k.jsonl
    $PY src_e1/predict.py --run results/smoke_e --data data/validation.csv --limit 24 --output results/smoke_e/pred.csv
    grep -q '\"prompt\": \"plain\"' results/smoke_e/meta.json
    cat results/smoke_e/fade_k.jsonl
    rm -rf results/smoke_e && touch results/smoke_e.done"
fi
$PY scripts/guard_e.py 450 450 d1_fewshot3/stats.json > logs/guard_e1.log 2>&1 || { note "STOPPED at guard e1"; exit 4; }
[ -f results/e1_fade/stats.json ] || run e1_fade $PY src_e1/train_grpo.py --name e1_fade --fade_steps 300
run e1_val $PY src_e1/predict.py --run results/e1_fade --data data/validation.csv --output results/e1_fade/val.csv
run e1_test $PY src_e1/predict.py --run results/e1_fade --data data/test.csv --output results/e1_fade/submission.csv
note "QUEUE6_DONE"
