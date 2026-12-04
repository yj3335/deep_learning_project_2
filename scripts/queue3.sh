#!/bin/bash
# Follow-ups after Run 1 (approved): A = q,v r=8 adapters (controlled variation), B = seed 43 replicate.
cd "$HOME/project2" || exit 1
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=./venv/bin/python
note() { echo "$(date -u '+%F %T')Z $*" >> logs/queue.log; }
waited=0
while true; do
  last=$(tail -n 1 logs/queue.log)
  case "$last" in
    *QUEUE_DONE*) break ;;
    *STOPPED*) note "queue3 not started: previous queue stopped"; exit 1 ;;
  esac
  sleep 15; waited=$((waited + 15))
  [ $waited -gt 10800 ] && { note "queue3 gave up waiting"; exit 1; }
done
one() { name=$1; shift
  [ -f "results/$name/stats.json" ] && { note "skip $name"; return 0; }
  $PY scripts/guard.py 450 6 > "logs/guard_$name.log" 2>&1 || { note "STOPPED at guard $name"; exit 4; }
  note "start $name"; $PY src/train_grpo.py --name "$name" --prompt fewshot "$@" > "logs/$name.log" 2>&1; rc=$?
  note "end $name exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at $name"; exit $rc; }
  $PY src/predict.py --run "results/$name" --data data/validation.csv --output "results/$name/val.csv" > "logs/${name}_val.log" 2>&1; rc=$?
  note "end ${name}_val exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at ${name}_val"; exit $rc; }; }
one run2_qv8 --lora starter
one run3_seed43 --seed 43
note "QUEUE3_DONE"
