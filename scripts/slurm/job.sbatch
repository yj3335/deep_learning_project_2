#!/bin/bash
# Template; partition/account still to be confirmed on burst. Submit: sbatch --export=ALL,QUEUE=<queue.json> job.sbatch
#SBATCH --job-name=arith-rl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export ARITH_RESULTS=$HOME/project2/results
cd "$HOME/project2" && ./venv/bin/python "$RELEASE/scripts/run_queue.py" "$QUEUE"
