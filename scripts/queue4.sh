#!/bin/bash
# D1 (fewshot3 prompt) and D2 (D1 + N*N-N repeated 5x), after queue3. Code: src_d3. Stops on any failure.
cd "$HOME/project2" || exit 1
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=./venv/bin/python
note() { echo "$(date -u '+%F %T')Z $*" >> logs/queue.log; }
waited=0
while true; do
  last=$(tail -n 1 logs/queue.log)
  case "$last" in
    *QUEUE3_DONE*) break ;;
    *STOPPED*) note "queue4 not started: previous queue stopped"; exit 1 ;;
  esac
  sleep 15; waited=$((waited + 15))
  [ $waited -gt 10800 ] && { note "queue4 gave up waiting"; exit 1; }
done
if [ ! -f results/smoke_d.done ]; then
  note "start smoke_d"
  $PY src_d3/train_grpo.py --name smoke_d --prompt fewshot3 --nnn_repeat 5 --steps 4 --eval_every 2 > logs/smoke_d.log 2>&1 \
    && $PY src_d3/predict.py --run results/smoke_d --data data/validation.csv --limit 24 --output results/smoke_d/pred.csv >> logs/smoke_d.log 2>&1; rc=$?
  note "end smoke_d exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at smoke_d"; exit $rc; }
  cp results/smoke_d/stats.json results/smoke_d_stats.json && rm -rf results/smoke_d && touch results/smoke_d.done
fi
one() { name=$1; shift
  [ -f "results/$name/stats.json" ] && { note "skip $name"; return 0; }
  $PY scripts/guard_d.py 450 4 smoke_d_stats.json > "logs/guard_$name.log" 2>&1 || { note "STOPPED at guard $name"; exit 4; }
  note "start $name"; $PY src_d3/train_grpo.py --name "$name" --prompt fewshot3 "$@" > "logs/$name.log" 2>&1; rc=$?
  note "end $name exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at $name"; exit $rc; }
  $PY src_d3/predict.py --run "results/$name" --data data/validation.csv --output "results/$name/val.csv" > "logs/${name}_val.log" 2>&1; rc=$?
  note "end ${name}_val exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at ${name}_val"; exit $rc; }; }
one d1_fewshot3
one d2_fewshot3_rw --nnn_repeat 5
note "QUEUE4_DONE"
