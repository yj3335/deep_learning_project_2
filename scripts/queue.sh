#!/bin/bash
# Pre-registered sequence: diagnosis+gate -> smoke -> starter baseline -> Run 1. Stops on any failure.
cd "$HOME/project2" || exit 1
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=./venv/bin/python
mkdir -p results logs
note() { echo "$(date -u '+%F %T')Z $*" >> logs/queue.log; }
step() { # step <marker file> <log name> <command...>
  marker=$1; log=$2; shift 2
  if [ -f "$marker" ]; then note "skip $log (marker exists)"; return 0; fi
  note "start $log"; "$@" > "logs/$log.log" 2>&1; rc=$?
  note "end $log exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at $log"; exit $rc; }; }
starter() { (cd data && ../venv/bin/python ../src/baseline.py "$@"); }

step results/diag.done diag bash -c "$PY src/diagnose.py && touch results/diag.done"

# smoke tests (5-step starter, 3-step ours, including final save and prediction); outputs removed
step results/smoke.done smoke bash -c "
  set -e
  (cd data && ../venv/bin/python ../src/baseline.py train --steps 5 --output ../results/smoke_starter)
  $PY src/train_grpo.py --name smoke_ours --prompt starter --steps 3 --eval_every 2
  $PY src/predict.py --run results/smoke_ours --data data/validation.csv --limit 24 --output results/smoke_ours/pred.csv
  ls -R results/smoke_starter results/smoke_ours | head -60
  rm -rf results/smoke_starter results/smoke_ours
  touch results/smoke.done"

# supplied starter baseline, unchanged (150 steps), then its own 64-token greedy predict
step results/starter/stats.json starter_train starter train --steps 150 --output ../results/starter
step results/starter/pred_val.done starter_val bash -c "cd data && ../venv/bin/python ../src/baseline.py predict --data validation.csv --output ../results/base_val_starter64.csv && ../venv/bin/python ../src/baseline.py predict --adapter ../results/starter/adapter --data validation.csv --output ../results/starter/val64.csv && touch ../results/starter/pred_val.done"

# Run 1
step results/run1/stats.json run1_train $PY src/train_grpo.py --name run1
step results/run1/val.metrics.json run1_val $PY src/predict.py --run results/run1 --data data/validation.csv --output results/run1/val.csv
step results/run1/submission.csv run1_test $PY src/predict.py --run results/run1 --data data/test.csv --output results/run1/submission.csv
note "QUEUE_DONE"
