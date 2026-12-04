#!/bin/bash
# F track (approved): untrained comparison -> gate (rule 1) -> smoke -> GRPO with the chosen prompt, seeds 42 and 43 ->
# validation, test predictions, robustness; then robustness v2 (per-question pass) for D1 seeds 42/43. Code: src_f.
cd "$HOME/project2" || exit 1
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY=./venv/bin/python
note() { echo "$(date -u '+%F %T')Z $*" >> logs/queue.log; }
run() { log=$1; shift; note "start $log"; "$@" > "logs/$log.log" 2>&1; rc=$?
  note "end $log exit=$rc"; [ $rc -eq 0 ] || { note "STOPPED at $log"; exit $rc; }; }
note "start queue8"
[ -f results/diag5.json ] && grep -q atomic_both results/diag5.json || run diag5 $PY src_f/diagnose5.py
note "start gate_f"; $PY scripts/gate_f.py > logs/gate_f.log 2>&1; rc=$?; note "end gate_f exit=$rc"
if [ $rc -eq 0 ]; then
  P=$(cat results/f_choice.txt)
  if [ ! -f results/smoke_f.done ]; then
    run smoke_f bash -c "set -e
      $PY src_f/train_grpo.py --name smoke_f --prompt $P --steps 4 --eval_every 2
      $PY src_f/predict.py --run results/smoke_f --data data/validation.csv --limit 24 --output results/smoke_f/pred.csv
      cp results/smoke_f/stats.json results/smoke_f_stats.json && rm -rf results/smoke_f && touch results/smoke_f.done"
  fi
  for S in 42 43; do
    N=f_${P}_s$S
    if [ ! -f results/$N/stats.json ]; then
      $PY scripts/guard_e.py 450 450 d1_fewshot3/stats.json > logs/guard_$N.log 2>&1 || { note "STOPPED at guard $N"; exit 4; }
      run $N $PY src_f/train_grpo.py --name $N --prompt $P --seed $S
    fi
    run ${N}_val $PY src_f/predict.py --run results/$N --data data/validation.csv --output results/$N/val.csv
    run ${N}_test $PY src_f/predict.py --run results/$N --data data/test.csv --output results/$N/submission.csv
    run robust_$N $PY src_f/robust.py results/$N $P $N
  done
else
  note "F track stopped by gate (rule 1)"
fi
run robust_d1v2 $PY src_f/robust.py results/d1_fewshot3 fewshot3 d1v2
run robust_d1s43v2 $PY src_f/robust.py results/d1_seed43 fewshot3 d1s43v2
note "QUEUE8_DONE"
