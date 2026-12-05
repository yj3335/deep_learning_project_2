#!/bin/bash
# On HPC: install an uploaded release into ~/project2/releases/<commit>/ (never overwrite an existing one), run tests.
# Usage: install_release.sh <tgz> <md5> [--defer-tests]   (defer while a training run uses the GPU; the queue then runs them first)
set -euo pipefail
TGZ=$1; EXPECT_MD5=$2
[ "$(md5sum "$TGZ" | cut -d' ' -f1)" = "$EXPECT_MD5" ] || { echo "md5 mismatch" >&2; exit 1; }
T=$(mktemp -d); tar xzf "$TGZ" -C "$T" 2>/dev/null; C=$(cat "$T/COMMIT")
D=$HOME/project2/releases/$C
if [ -d "$D" ]; then echo "release $C already installed"; rm -rf "$T"; else mv "$T" "$D"; chmod -R a-w "$D"; fi
export HF_HOME=$HOME/project2/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ "${3:-}" = "--defer-tests" ]; then echo "tests deferred to the queue"; else
  cd "$D" && "$HOME/project2/venv/bin/python" -m unittest discover -s tests 2>&1 | tail -3; fi
echo "$D"
