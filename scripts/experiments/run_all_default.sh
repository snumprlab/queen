#!/usr/bin/env bash
# Main table: every benchmark at the default budget, plus the Full-KV reference.
#   bash scripts/experiments/run_all_default.sh "4,5,6,7"
set -euo pipefail
GPUS=${1:-0}
cd "$(dirname "$0")/../.."
for BENCH in aime25 math500 lcb; do
  for METHOD in queen fullkv; do
    echo "=== $BENCH / $METHOD ==="
    python scripts/dispatch.py --benchmark "$BENCH" --method "$METHOD" --gpus "$GPUS"
  done
done
