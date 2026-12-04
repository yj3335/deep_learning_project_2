#!/bin/bash
# On HPC: run a queue file from an installed release, detached. Usage: launch_queue.sh <release_commit> <queue.json>
set -euo pipefail
export RELEASE=$HOME/project2/releases/$1
export PYTHONPATH=$RELEASE ARITH_RESULTS=$HOME/project2/results HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PROJECT_HOME=$HOME/project2
cd "$HOME/project2"
nohup setsid "$HOME/project2/venv/bin/python" "$RELEASE/scripts/run_queue.py" "$RELEASE/$2" > logs/runner.out 2>&1 < /dev/null &
echo "launched runner pid $!"
