#!/bin/bash
# After queue8: D1's trained adapter with fewshot3 vs atomic_sub prompts (generation only, train rows).
cd "$HOME/project2" || exit 1
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
note() { echo "$(date -u '+%F %T')Z $*" >> logs/queue.log; }
while ! tail -n 1 logs/queue.log | grep -qE 'QUEUE8_DONE|STOPPED'; do sleep 15; done
note "start diag6_d1_atomic_sub"
ADAPTER=results/d1_fewshot3 OUT=diag6_d1.json ./venv/bin/python src_f/diagnose5.py fewshot3 atomic_sub > logs/diag6.log 2>&1
note "end diag6_d1_atomic_sub exit=$?"; note "QUEUE9_DONE"
