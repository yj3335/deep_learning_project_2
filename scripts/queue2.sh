#!/bin/bash
# Stage A smoke -> starter baseline (unchanged) -> guard -> Run 1 (few-shot prompt). Stops on any failure.
cd "$HOME/project2" || exit 1
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=./venv/bin/python
mkdir -p results logs
note() { echo "$(date -u '+%F %T')Z $*" >> logs/queue.log; }
step() { marker=$1; log=$2; shift 2
  if [ -f "$marker" ]; then note "skip $log"; return 0; fi
  note "start $log"; "$@" > "logs/$log.log" 2>&1; rc=$?
  note "end $log exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at $log"; exit $rc; }; }
step results/smoke.done smoke bash -c "
  set -e
  (cd data && ../venv/bin/python ../src/baseline.py train --steps 5 --output ../results/smoke_starter)
  $PY src/train_grpo.py --name smoke_ours --prompt fewshot --steps 6 --eval_every 3
  $PY src/predict.py --run results/smoke_ours --data data/validation.csv --limit 24 --output results/smoke_ours/pred.csv
  cp results/smoke_ours/stats.json results/smoke_ours_stats.json
  rm -rf results/smoke_starter results/smoke_ours
  touch results/smoke.done"
step results/starter/stats.json starter_train bash -c "cd data && ../venv/bin/python ../src/baseline.py train --steps 150 --output ../results/starter"
step results/starter/pred_val.done starter_val bash -c "cd data && ../venv/bin/python ../src/baseline.py predict --data validation.csv --output ../results/base_val_starter64.csv && ../venv/bin/python ../src/baseline.py predict --adapter ../results/starter/adapter --data validation.csv --output ../results/starter/val64.csv && touch ../results/starter/pred_val.done"
note "guard"; $PY scripts/guard.py 450 6 > logs/guard.log 2>&1 || { note "STOPPED at guard"; exit 4; }
step results/run1/stats.json run1_train $PY src/train_grpo.py --name run1 --prompt fewshot
step results/run1/val.metrics.json run1_val $PY src/predict.py --run results/run1 --data data/validation.csv --output results/run1/val.csv
step results/run1/submission.csv run1_test $PY src/predict.py --run results/run1 --data data/test.csv --output results/run1/submission.csv
note "QUEUE_DONE"
