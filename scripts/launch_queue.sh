#!/bin/bash
# On HPC: run queue files (paths inside the release) in order, detached. Usage: launch_queue.sh <release_commit> <queue.json> [queue2.json ...]
# Waits for any active runner to finish first (blocking lock), so it is safe to call while a runner is busy.
# Two GPUs: CUDA_VISIBLE_DEVICES=1 RUNNER_LOCK=.runner1.lock launch_queue.sh ... runs a second, independent runner.
set -euo pipefail
export RELEASE=$HOME/project2/releases/$1
export PYTHONPATH=$RELEASE ARITH_RESULTS=$HOME/project2/results HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PROJECT_HOME=$HOME/project2
cd "$HOME/project2"
Q=(); for q in "${@:2}"; do Q+=("$RELEASE/$q"); done
nohup setsid "$HOME/project2/venv/bin/python" "$RELEASE/scripts/run_queue.py" --wait "${Q[@]}" >> logs/runner.out 2>&1 < /dev/null &
echo "launched runner pid $!"
