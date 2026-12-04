#!/bin/bash
# Build an immutable release tarball of the committed tree (refuses a dirty tree): release-<commit>.tgz
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "$(git status --porcelain -- arith_rl configs scripts tests data)" ]; then echo "commit first: tree is dirty" >&2; exit 1; fi
C=$(git rev-parse --short=12 HEAD)
OUT=${1:-/private/tmp/release-$C.tgz}
TMP=$(mktemp -d); git archive --format=tar HEAD arith_rl configs scripts tests data DESIGN.md | tar -x -C "$TMP"
echo "$C" > "$TMP/COMMIT"
COPYFILE_DISABLE=1 tar czf "$OUT" -C "$TMP" . ; rm -rf "$TMP"
echo "$OUT $(md5 -q "$OUT" 2>/dev/null || md5sum "$OUT" | cut -d' ' -f1) $C"
